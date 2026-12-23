"""
调度环境 V3 (SchedulingEnvV3)
集成预测模块、任务迁移与能耗感知奖励
"""

import logging

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, List, Optional
from collections import deque

from config import Config
from predictor import WorkloadPredictor

logger = logging.getLogger(__name__)

class Task:
    """任务对象"""
    def __init__(self, task_id: int, workload: float, data_size: float, urgency: float = 0.5):
        self.task_id = task_id
        self.workload = workload  # GFLOPs
        self.data_size = data_size  # MB
        self.urgency = urgency  # 0-1
        
        self.remaining_workload = workload
        self.assigned_node = -1
        self.progress = 0.0
        self.is_completed = False
        self.total_time = 0.0
        self.wait_time = 0.0
        self.migration_count = 0  # 防止无限迁移
        
        
        # 计算Deadline (基于P100基准)
        # 严格Deadline: P100处理时间 * (1 + (1-urgency))
        # urgency=1.0 -> 1x time; urgency=0.0 -> 2x time
        base_time = workload / 9300.0
        self.deadline = base_time * (1.0 + (1.0 - urgency) * 2.0)

    def process(self, compute_power: float, time_step: float) -> float:
        # Return the workload processed during this simulation step.
        """处理任务"""
        work_done = min(compute_power * time_step, self.remaining_workload)
        self.remaining_workload -= work_done
        self.progress = 1.0 - (self.remaining_workload / self.workload)
        self.total_time += time_step
        
        if self.remaining_workload <= 1e-5:
            self.is_completed = True
            self.remaining_workload = 0
            
        return work_done

class SchedulingEnvV3(gym.Env):
    """
    集成预测与能耗感知的调度环境
    
    动作空间 (13维):
    - 0-3: ASSIGN (分配新任务到节点)
    - 4-7: OFFLOAD (迁移任务到节点)
    - 8-11: RELOAD (重载任务到节点)
    - 12: WAIT (等待)
    """
    
    def __init__(
        self,
        use_predictor: bool = True,
        predictor_model_path: str = None,
        predictor_scaler_path: str = None,
        predictor_use_vmd: bool = True,
        *,
        max_steps: Optional[int] = None,
    ):
        super().__init__()
        if max_steps is None:
            max_steps = Config.MAX_TIME_HORIZON
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        
        # 配置加载
        self.num_nodes = len(Config.NODE_CAPACITIES)
        self.capacities = np.array(Config.NODE_CAPACITIES)
        self.bandwidths = np.array(Config.NODE_BANDWIDTHS)
        self.base_power = np.array(Config.BASE_POWER)
        self.idle_power = np.array(Config.IDLE_POWER)
        
        self.max_active_tasks = 16  # 增加并发任务数
        
        # 动作空间
        self.action_space = spaces.Discrete(13)
        
        # 状态空间 (25维)
        # [0-3] Caps, [4-7] Loads, [8-11] Queues
        # [12-14] Task (Workload, Data, Urgency)
        # [15-17] Prediction (t+1, t+2, t+3)
        # [18-21] Idle Times
        # [22] Balance, [23] Completion%, [24] Time%
        self.state_dim = 25
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.state_dim,), dtype=np.float32
        )
        
        # 预测模块
        self.use_predictor = use_predictor
        self.predictor = None
        if use_predictor:
            try:
                model_path = Config.PREDICTION_MODEL_PATH if predictor_model_path is None else predictor_model_path
                scaler_path = Config.SCALER_PATH if predictor_scaler_path is None else predictor_scaler_path
                self.predictor = WorkloadPredictor(
                    model_path=model_path,
                    scaler_path=scaler_path,
                    use_vmd=predictor_use_vmd
                )
                print(f"[OK] Prediction module integrated (VMD={predictor_use_vmd})")
                print(f"     Model: {model_path}")
            except Exception as e:
                if predictor_model_path is not None or predictor_scaler_path is not None:
                    raise
                print(f"[WARNING] Prediction module load failed: {e}")
                self.use_predictor = False
        
        # 运行时状态
        self.active_tasks: List[Task] = []
        self.wait_queue = deque(maxlen=Config.MAX_QUEUE_LENGTH)
        self.pending_task: Optional[Task] = None
        
        self.current_time = 0.0
        self.current_step = 0
        self.max_steps = max_steps
        
        # 统计
        self.total_energy = 0.0
        self.completed_count = 0
        self.violate_count = 0
        
        # 历史负载用于预热预测器
        self.workload_history = []

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        # Gymnasium reset returns the initial observation and info dictionary.
        """Reset the episode, optionally supplying workload history via options["history_data"]."""
        super().reset(seed=seed)
        
        self.active_tasks = []
        self.wait_queue.clear()
        self.current_time = 0.0
        self.current_step = 0
        self.total_energy = 0.0
        self.completed_count = 0
        self.violate_count = 0
        
        # 生成初始任务
        self.pending_task = self._generate_task()
        
        # 重置预测器并预热
        if self.use_predictor:
            self.predictor.reset()
            history = getattr(self, "history_data", None)
            if options is not None:
                history = options.get("history_data", history)
            if history is not None:
                required = self.predictor.get_buffer_status()["required_for_prediction"]
                for workload in history[-required:]:
                    self.predictor.update_history(workload)
        
        return self._get_state(), self._get_info()

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action!r} is outside the scheduling action space")
        action = int(action)
        energy_before_action = self.total_energy
        self.current_step += 1
        reward = 0.0
        action_type = "UNKNOWN"
        
        # === 1. 执行动作 ===
        if action < 4:  # ASSIGN (0-3)
            action_type = "ASSIGN"
            node_id = action
            if self.pending_task:
                self._assign_task(self.pending_task, node_id)
                self.pending_task = None
            elif len(self.wait_queue) > 0:
                task = self.wait_queue.popleft()
                self._assign_task(task, node_id)
            else:
                reward -= 5.0 # 无效Assign惩罚
                
        elif action < 8: # OFFLOAD (4-7) -> To Node X
            action_type = "OFFLOAD"
            target_node = action - 4
            reward += self._execute_migration(target_node, mode='offload')
            
        elif action < 12: # RELOAD (8-11) -> To Node X
            action_type = "RELOAD"
            target_node = action - 8
            reward += self._execute_migration(target_node, mode='reload')
            
        else: # WAIT (12)
            action_type = "WAIT"
            if self.pending_task:
                if len(self.wait_queue) < self.wait_queue.maxlen:
                    self.wait_queue.append(self.pending_task)
                    self.pending_task = None
                    reward -= 5.0  # Explicit wait penalty to prevent endless stalling
                else:
                    reward -= 10.0 # 队列满惩罚
            else:
                 reward -= 5.0 # 空闲等待也给予轻微惩罚，鼓励分配或迁移动作
        
        transfer_energy = self.total_energy - energy_before_action

        # === 2. 环境演化 (Time Step) ===
        # 模拟时间流逝: 1秒
        step_duration = 1.0 
        self.current_time += step_duration
        
        # 节点计算
        step_energy = 0.0
        time_penalty = 0.0
        
        completed_this_step = []
        
        for i in range(self.num_nodes):
            node_tasks = [t for t in self.active_tasks if t.assigned_node == i]
            
            # 功耗计算
            if len(node_tasks) > 0:
                power = self.base_power[i]
                compute_per_task = self.capacities[i] / len(node_tasks)
            else:
                power = self.idle_power[i]
                compute_per_task = 0
                
            step_energy += power * step_duration
            
            # 任务处理
            for task in node_tasks:
                work_done = task.process(compute_per_task, step_duration)
                
                # 检查超时 (即时惩罚)
                # if task.total_time > task.deadline:
                #    time_penalty += 1.0 
                    
                if task.is_completed:
                    completed_this_step.append(task)
                    reward += self._calculate_completion_reward(task, i)
        
        self.total_energy += step_energy
        
        # 移除已完成
        for t in completed_this_step:
            self.active_tasks.remove(t)
            self.completed_count += 1
            
        # === 3. 生成新任务 ===
        if not self.pending_task and len(self.active_tasks) < self.max_active_tasks:
            # 模拟随机任务到达
            if self.np_random.random() < 0.6: 
                self.pending_task = self._generate_task()
                # 更新预测器历史
                if self.use_predictor:
                     # 简单用workload作为时序输入
                     self.predictor.update_history(self.pending_task.workload)

        # === 4. 状态与终止 ===
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        info = self._get_info()
        info['energy'] = step_energy
        info['transfer_energy'] = transfer_energy
        info['total_energy'] = self.total_energy
        info['action_type'] = action_type
        
        return self._get_state(), reward, terminated, truncated, info

    def _assign_task(self, task: Task, node_id: int):
        task.assigned_node = node_id
        
        # 传输能耗/时间 (如果是云端)
        if node_id == 3: # Cloud
            transfer_time = task.data_size / self.bandwidths[3]
            task.total_time += transfer_time
            # 增加一次性传输能耗
            self.total_energy += Config.NETWORK_POWER * transfer_time
            
        self.active_tasks.append(task)

    def _execute_migration(self, target_node: int, mode: str) -> float:
        """执行任务迁移"""
        # 简单的策略：
        # Offload: 从最忙的节点找一个大任务移到 target
        # Reload: 从高性能节点找一个快完成的任务移到 target
        
        best_task = None
        source_node = -1
        
        if mode == 'offload':
            # 找负载最高的非目标节点
            loads = [self._get_node_load(i) for i in range(self.num_nodes)]
            candidates = [(i, l) for i, l in enumerate(loads) if i != target_node]
            candidates.sort(key=lambda x: x[1], reverse=True)
            
            for nid, _ in candidates:
                tasks = [t for t in self.active_tasks if t.assigned_node == nid and t.migration_count < 2]
                if tasks:
                    # 选剩余工作量最大的
                    best_task = max(tasks, key=lambda t: t.remaining_workload)
                    source_node = nid
                    break
                    
        elif mode == 'reload':
            # 找高性能节点 (1, 2, 3) 且不是目标节点
            high_perf_nodes = [1, 2, 3]
            if target_node in high_perf_nodes: high_perf_nodes.remove(target_node)
            
            for nid in high_perf_nodes:
                tasks = [t for t in self.active_tasks if t.assigned_node == nid and t.migration_count < 2]
                # 选进度 > 70% 的
                near_done = [t for t in tasks if t.progress > 0.7]
                if near_done:
                    best_task = max(near_done, key=lambda t: t.progress)
                    source_node = nid
                    break
        
        if best_task:
            # 迁移成本
            transfer_cost = 0.0
            if target_node == 3 or source_node == 3: # 涉及云端
                transfer_cost = best_task.data_size / self.bandwidths[3]
                self.total_energy += Config.NETWORK_POWER * transfer_cost
                
            best_task.assigned_node = target_node
            best_task.total_time += transfer_cost
            best_task.migration_count += 1
            
            # 迁移本身的惩罚: 防止Agent无限倒腾任务
            # 我们返回一个负的即时反馈，强迫其仅在长远收益高于5.0时才迁移
            return -5.0 
        
        return -2.0 # 无效迁移惩罚

    def _calculate_completion_reward(self, task: Task, node_id: int) -> float:
        """
        核心奖励函数: 延迟 - 能耗 - 超时
        """
        # 1. 延迟奖励
        latency_ratio = task.total_time / task.deadline
        if latency_ratio <= 1.0:
            latency_reward = 100.0 * (1.0 - latency_ratio)
        else:
            latency_reward = 0.0
            self.violate_count += 1
            
        # 2. 能耗惩罚
        # task energy 估算: power * time
        # 注意: total_time 包含了 wait + queues + compute
        # 这里简化计算 compute energy
        avg_power = self.base_power[node_id]
        energy_consumed = avg_power * task.total_time
        
        if node_id == 3:
            energy_consumed += Config.NETWORK_POWER * (task.data_size / self.bandwidths[3])
            
        energy_penalty = 30.0 * (energy_consumed / Config.MAX_ENERGY_PER_TASK)
        
        # 3. 超时硬惩罚
        if latency_ratio > 1.0:
            violation = latency_ratio - 1.0
            timeout_penalty = 50.0 + 100.0 * violation
        else:
            timeout_penalty = 0.0
            
        return latency_reward - energy_penalty - timeout_penalty

    def _generate_task(self) -> Task:
        # 生成符合数据集分布的任务
        # Workload: 2e5 - 3e5, Data: 5-50
        workload = self.np_random.uniform(50000, 300000) 
        data_size = self.np_random.uniform(5.0, 50.0)
        urgency = self.np_random.random()
        return Task(self.current_step, workload, data_size, urgency)

    def _get_node_load(self, node_id: int) -> float:
        tasks = [t for t in self.active_tasks if t.assigned_node == node_id]
        total_rem = sum(t.remaining_workload for t in tasks)
        # 归一化: 假设满载是 10秒的处理量
        return min(1.0, total_rem / (self.capacities[node_id] * 10.0))

    def _get_state(self) -> np.ndarray:
        state = []
        
        # [0-3] Capacities (Norm)
        state.extend(self.capacities / 13950.0)
        
        # [4-7] Loads
        for i in range(self.num_nodes):
            state.append(self._get_node_load(i))
            
        # [8-11] Queues
        for i in range(self.num_nodes):
            count = len([t for t in self.active_tasks if t.assigned_node == i])
            state.append(min(1.0, count / 10.0))
            
        # [12-14] Pending Task
        if self.pending_task:
            state.append(self.pending_task.workload / 300000.0)
            state.append(self.pending_task.data_size / 50.0)
            state.append(self.pending_task.urgency)
        else:
            state.extend([0, 0, 0])
            
        # [15-17] Predictions
        # 获取未来3步预测
        preds = [0.0, 0.0, 0.0]
        if self.use_predictor and self.predictor.get_buffer_status()['ready_for_prediction']:
            # The current predictor supplies a one-step forecast.
            try:
                p1 = self.predictor.predict_next_workload()
                if np.isfinite(p1):
                    preds = [p1, p1, p1]
            except Exception:
                logger.debug("Workload forecast failed, using zero forecasts", exc_info=True)
        state.extend(np.clip(preds, 0.0, 1.0))
        
        # [18-21] Idle Times (简化: 1 - load)
        for i in range(self.num_nodes):
            state.append(1.0 - self._get_node_load(i))
            
        # [22] Balance (std of loads)
        loads = [self._get_node_load(i) for i in range(self.num_nodes)]
        state.append(np.std(loads))
        
        # [23] Completion Ratio
        state.append(self.completed_count / max(1, self.current_step))
        
        # [24] Time Progress
        state.append(self.current_step / self.max_steps)
        
        # Return the observation in the dtype declared by the observation space.
        return np.array(state, dtype=np.float32)

    def _get_info(self):
        """Report elapsed time, cumulative episode counters, and queued work."""
        return {
            'time': self.current_time,
            'completed': self.completed_count,
            'energy': self.total_energy,
            'total_energy': self.total_energy,
            'violates': self.violate_count,
            'pending': 1 if self.pending_task else 0,
            'waiting': len(self.wait_queue)
        }
    
    def _getActionMask(self):
        """Return one flag per action, with 1 marking a legal action."""
        mask = np.ones(13, dtype=np.int8)
        
        has_pending = (self.pending_task is not None) or (len(self.wait_queue) > 0)
        
        # ASSIGN (0-3): 必须有待分配任务
        if not has_pending:
            mask[0:4] = 0
            
        # OFFLOAD (4-7): 必须有活跃任务可迁
        # 增加限制: 必须有 migration_count < 2 的任务，否则不让迁
        migratable_tasks = [t for t in self.active_tasks if t.migration_count < 2]
        reload_sources = {
            task.assigned_node for task in migratable_tasks
            if task.assigned_node in (1, 2, 3) and task.progress > 0.7
        }
        # A migration target needs an eligible task already on another node.
        for node in range(self.num_nodes):
            mask[4 + node] = any(task.assigned_node != node for task in migratable_tasks)
            mask[8 + node] = any(source != node for source in reload_sources)
             
        # WAIT (12): 必须有pending task且队列未满
        if not self.pending_task or len(self.wait_queue) >= self.wait_queue.maxlen:
            mask[12] = 0
        else:
            # Bug fix: Disable WAIT if there exists a completely idle node.
            # This forces the agent to assign tasks if resources are completely free
            # preventing the degenerate strategy of pure queueing.
            idle_exists = False
            for i in range(self.num_nodes):
                tasks_on_node = [t for t in self.active_tasks if t.assigned_node == i]
                if len(tasks_on_node) == 0:
                    idle_exists = True
                    break
            if idle_exists:
                mask[12] = 0
                
        # --- Fallback Safety Mechanism ---
        # gym wrappers (and heuristics) crash if np.where(mask > 0)[0] is empty.
        if np.sum(mask) == 0:
            # If nothing else is valid (no pending, no migratable, wait queue full/disabled)
            # Force at least one valid action (e.g. random node assignment) to allow episode to continue
            mask[0:4] = 1
                
        return mask

