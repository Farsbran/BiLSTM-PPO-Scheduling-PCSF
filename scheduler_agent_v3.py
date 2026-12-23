"""
调度代理 V3 (SchedulerAgentV3)
使用 Maskable PPO 训练集成环境
"""

from pathlib import Path
import numpy as np
import torch
from typing import Dict, Optional
import gymnasium as gym

from stable_baselines3 import PPO, DQN
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from scheduling_env_v3 import SchedulingEnvV3
from config import Config

def mask_fn(env: gym.Env) -> np.ndarray:
    """Expose the environment's legal actions to ActionMasker."""
    return env._getActionMask()

class SchedulerAgentV3:
    """
    V3 调度代理
    """
    
    def __init__(self, env: SchedulingEnvV3, verbose: int = 1):
        self.env = env
        self.verbose = verbose
        
        # 包装环境
        self.wrapped_env = ActionMasker(env, mask_fn)
        
        # 初始化 MaskablePPO
        self.model = MaskablePPO(
            "MlpPolicy",
            self.wrapped_env,
            learning_rate=Config.LEARNING_RATE,
            n_steps=Config.N_STEPS,
            batch_size=Config.BATCH_SIZE,
            n_epochs=Config.N_EPOCHS,
            gamma=Config.GAMMA,
            gae_lambda=Config.GAE_LAMBDA,
            clip_range=Config.CLIP_RANGE,
            ent_coef=Config.ENT_COEF,
            vf_coef=Config.VF_COEF,
            max_grad_norm=Config.MAX_GRAD_NORM,
            verbose=verbose,
            device=Config.DEVICE,
            # The policy and value networks each use hidden layers of size 256 and 128.
            policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[256, 128]))
        )
        
    def train(self, total_timesteps: int = Config.TOTAL_TIMESTEPS, save_path: str = "models/ppo_v3", *, progress_bar: bool = True):
        """Train PPO for the requested budget and save when a path is supplied."""
        if total_timesteps < 1:
            raise ValueError("total_timesteps must be at least 1")
        print(f"Training for {total_timesteps} timesteps...")
        self.model.learn(total_timesteps=total_timesteps, progress_bar=progress_bar)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            self.model.save(save_path)
            print(f"Model saved to {save_path}")
            
    def predict(self, state, deterministic=True):
        # Pass the current legal-action mask to the PPO policy.
        mask = self.env._getActionMask()
        action, _ = self.model.predict(state, action_masks=mask, deterministic=deterministic)
        return action

class RandomAgentV3:
    """Sample uniformly among legal actions using the supplied seed when set."""

    def __init__(self, env, seed: Optional[int] = None):
        self.env = env
        self.rng = np.random.default_rng(seed) if seed is not None else np.random
        
    def predict(self, state, deterministic=True):
        mask = self.env._getActionMask()
        valid = np.where(mask > 0)[0]
        return self.rng.choice(valid)

class GreedyAgentV3:
    """
    能耗感知贪婪代理
    - 优先选择能满足Deadline且功耗最低的节点
    - 否则选择负载最低的节点
    """
    def __init__(self, env):
        self.env = env
        
    def predict(self, state, deterministic=True):
        mask = self.env._getActionMask()
        
        # 1. 如果有 WAIT 且正在等待: 略过 (这里简化: 贪婪代理不等待)
        
        # 2. 尝试 ASSIGN (0-3)
        if np.sum(mask[0:4]) > 0:
            best_node = -1
            min_score = float('inf')
            
            # 获取任务信息
            task = self.env.pending_task
            if not task and self.env.wait_queue:
                task = self.env.wait_queue[0]
                
            if task:
                for i in range(4):
                    if mask[i] == 0: continue
                    
                    # 估算时间
                    load = self.env._get_node_load(i)
                    cap = self.env.capacities[i]
                    # 简单排队模型: time = (queue_work + task_work) / cap
                    # 这里 _get_node_load 返回的是归一化负载，还原一下
                    # queue_work = load * cap * 10 
                    est_time = (load * 10 + task.workload/cap) 
                    if i == 3: # Cloud transfer
                        est_time += task.data_size / self.env.bandwidths[3]
                        
                    # 估算能耗
                    power = self.env.base_power[i]
                    energy = power * est_time
                    if i == 3:
                         energy += 50 * (task.data_size / self.env.bandwidths[3])
                    
                    # 评分: 如果超时，惩罚很大; 否则就是能耗
                    deadline = task.deadline
                    score = energy
                    if est_time > deadline:
                        score += 10000 * (est_time - deadline)
                        
                    if score < min_score:
                        min_score = score
                        best_node = i
            
            if best_node != -1:
                return best_node
                
        # 3. 否则随机有效动作
        valid = np.where(mask > 0)[0]
        return np.random.choice(valid)

class LocalOnlyAgentV3:
    """
    全本地执行代理
    始终尝试分配给 Node 0 (Local)。如果 Node 0 无法分配(mask==0)，则回退到随机合法动作。
    """
    def __init__(self, env):
        self.env = env
        
    def predict(self, state, deterministic=True):
        mask = self.env._getActionMask()
        
        # Action 0 is Assign to Node 0 (Local)
        if mask[0] > 0:
            return 0
            
        # Fallback
        valid = np.where(mask > 0)[0]
        return np.random.choice(valid)

class EdgeOnlyAgentV3:
    """
    全边缘执行代理
    始终尝试分配给 Node 1 或 Node 2 (Edge)。挑选负载较轻的那个。
    如果 Node 1 和 Node 2 都无法分配，则回退到随机合法动作。
    """
    def __init__(self, env):
        self.env = env
        
    def predict(self, state, deterministic=True):
        mask = self.env._getActionMask()
        
        # Action 1 = Assign to Node 1, Action 2 = Assign to Node 2
        valid_edges = []
        if mask[1] > 0: valid_edges.append(1)
        if mask[2] > 0: valid_edges.append(2)
        
        if valid_edges:
            if len(valid_edges) == 1:
                return valid_edges[0]
            else:
                # Prefer the lower-load node, with Node 1 winning ties.
                load1 = self.env._get_node_load(1)
                load2 = self.env._get_node_load(2)
                return 1 if load1 <= load2 else 2
                
        # Fallback
        valid = np.where(mask > 0)[0]
        return np.random.choice(valid)

class DQNAgentV3:
    """
    DQN代理包装器 (适用反应式基线)
    """
    def __init__(self, env, verbose: int = 1):
        self.env = env
        self.verbose = verbose
        
        # Standard DQN from Stable-Baselines3 (no built-in ActionMasker support out of the box like MaskablePPO)
        self.model = DQN(
            "MlpPolicy",
            self.env,
            learning_rate=Config.LEARNING_RATE,
            buffer_size=100000,
            learning_starts=1000,
            batch_size=Config.BATCH_SIZE,
            gamma=Config.GAMMA,
            exploration_fraction=0.1,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            train_freq=4,
            gradient_steps=1,
            verbose=verbose,
            device=Config.DEVICE,
            policy_kwargs=dict(net_arch=[256, 128])
        )

    def train(self, total_timesteps: int = Config.TOTAL_TIMESTEPS, save_path: str = "models/dqn_v3", *, progress_bar: bool = True):
        if total_timesteps < 1:
            raise ValueError("total_timesteps must be at least 1")
        print(f"Training DQN for {total_timesteps} timesteps...")
        self.model.learn(total_timesteps=total_timesteps, progress_bar=progress_bar)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            self.model.save(save_path)
            print(f"Model saved to {save_path}")

    def predict(self, state, deterministic=True):
        """
        在评估时选择 Q 值最大的合法动作。deterministic 参数用于兼容其他代理的调用接口。
        """
        mask = self.env._getActionMask()
        
        # Convert state to tensor
        obs = torch.as_tensor(state, device=self.model.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model.q_net(obs)
            
        q_values = q_values.cpu().numpy()[0]
        
        # 给非法的动作设定极小值
        masked_q_values = np.where(mask > 0, q_values, -np.inf)
        action = np.argmax(masked_q_values)
        return action

if __name__ == "__main__":
    # Test
    env = SchedulingEnvV3()
    agent = SchedulerAgentV3(env)
    print("Agent initialized")
