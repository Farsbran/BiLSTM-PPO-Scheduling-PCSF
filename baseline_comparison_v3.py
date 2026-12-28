"""
基线对比实验 V3 - 集成预测与能耗感知
Baseline Comparison V3 with Prediction Integration & Energy Awareness
"""

import argparse
from importlib import import_module
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict

from scheduling_env_v3 import SchedulingEnvV3
from scheduler_agent_v3 import SchedulerAgentV3, RandomAgentV3, GreedyAgentV3, LocalOnlyAgentV3, EdgeOnlyAgentV3, DQNAgentV3
from config import Config

# For Prediction Baselines
from predictor import WorkloadPredictor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Bidirectional, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from statsmodels.tsa.arima.model import ARIMA

# 设置绘图规范 (7磅 宋体, 英文字母变量通过 $mathtext$ 利用 stix 渲染为 Times New Roman 风格)
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['font.family'] = 'SimSun'
plt.rcParams['font.size'] = 21.0
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 0.6
plt.rcParams['lines.linewidth'] = 1.0
plt.rcParams['mathtext.fontset'] = 'stix'

class BaselineComparisonV3:
    
    def __init__(self, result_dir: str = "results/scheduling_results_v3", *, evaluation_seed: int | None = None,
                 policy_dir: str | Path = "models", progress_bar: bool = True):
        self.result_dir = result_dir
        if evaluation_seed is not None and evaluation_seed < 0:
            raise ValueError("evaluation_seed must be non-negative")
        self.evaluation_seed = evaluation_seed
        self.policy_dir = Path(policy_dir)
        self.progress_bar = progress_bar
        os.makedirs(result_dir, exist_ok=True)
        # Store results separately for groups to visualize them separately
        self.results_group1 = {}
        self.results_group2 = {}
        
        print("="*70)
        print("Baseline Comparison V3 - Extended Groups")
        print("="*70)

    def run_group1_baselines(self, n_episodes: int = 10, ppo_timesteps: int = Config.TOTAL_TIMESTEPS):
        """
        Group 1: PPO with Prediction vs Local-Only vs Edge-Only vs Random vs Greedy
        """
        print("\n" + "="*50)
        print("Running Group 1 Baselines (Static & Heuristics)")
        print("="*50)
        
        env = SchedulingEnvV3(use_predictor=True)
        
        # 1. Random Agent
        print("\n--- Random Agent ---")
        random_agent = RandomAgentV3(env, seed=self.evaluation_seed)
        self.results_group1['Random'] = self._evaluate_agent(random_agent, env, n_episodes)
        
        # 2. Greedy Agent (Energy-Aware)
        print("\n--- Greedy Agent (Energy-Aware) ---")
        greedy_agent = GreedyAgentV3(env)
        self.results_group1['Greedy'] = self._evaluate_agent(greedy_agent, env, n_episodes)
        
        # 3. Local-Only Agent
        print("\n--- Local-Only Agent ---")
        local_agent = LocalOnlyAgentV3(env)
        self.results_group1['Local-Only'] = self._evaluate_agent(local_agent, env, n_episodes)
        
        # 4. Edge-Only Agent
        print("\n--- Edge-Only Agent ---")
        edge_agent = EdgeOnlyAgentV3(env)
        self.results_group1['Edge-Only'] = self._evaluate_agent(edge_agent, env, n_episodes)
        
        # 5. PPO Agent (With Prediction - Active)
        print("\n--- PPO Agent (With Prediction) ---")
        ppo_agent = SchedulerAgentV3(env, verbose=1)
        model_path = self.policy_dir / "ppo_v3_with_pred.zip"
        if not model_path.is_file():
            print(f"Training PPO (With Prediction) for {ppo_timesteps} timesteps...")
            ppo_agent.train(total_timesteps=ppo_timesteps, save_path=model_path, progress_bar=self.progress_bar)
        else:
            print("Loading pre-trained PPO model (With Prediction)...")
            from sb3_contrib import MaskablePPO
            ppo_agent.model = MaskablePPO.load(model_path, env=ppo_agent.wrapped_env)
            
        self.results_group1['PPO (w/ Pred)'] = self._evaluate_agent(ppo_agent, env, n_episodes)
        
        self._visualize_results(self.results_group1, 'group1_comparison.svg', '第 1 组: PPO (主动式) vs 启发式/静态基线\nGroup 1: PPO (Active) vs Heuristic/Static Baselines')
        self._save_results(self.results_group1, 'group1_results')
        self._print_summary(self.results_group1, 'Group 1 Summary')

    def run_group2_baselines(self, n_episodes: int = 10, ppo_timesteps: int = Config.TOTAL_TIMESTEPS):
        """
        Group 2: PPO with Prediction vs PPO w/o Prediction vs DQN w/o Prediction
        """
        print("\n" + "="*50)
        print("Running Group 2 Baselines (RL / Reactive)")
        print("="*50)
        
        # PPO with prediction results are copied to compare if already run, else we evaluate
        env_with_pred = SchedulingEnvV3(use_predictor=True)
        if 'PPO (w/ Pred)' in self.results_group1:
            self.results_group2['PPO (w/ Pred)'] = self.results_group1['PPO (w/ Pred)']
        else:
            print("\n--- PPO Agent (With Prediction) ---")
            ppo_pred = SchedulerAgentV3(env_with_pred, verbose=0)
            model_path_pred = self.policy_dir / "ppo_v3_with_pred.zip"
            if not model_path_pred.is_file():
                print("Training PPO (With Predictor)...")
                ppo_pred.train(total_timesteps=ppo_timesteps, save_path=model_path_pred, progress_bar=self.progress_bar)
            else:
                from sb3_contrib import MaskablePPO
                ppo_pred.model = MaskablePPO.load(model_path_pred, env=ppo_pred.wrapped_env)
            self.results_group2['PPO (w/ Pred)'] = self._evaluate_agent(ppo_pred, env_with_pred, n_episodes)

        env_no_pred = SchedulingEnvV3(use_predictor=False)
        
        # 2. PPO Agent (Without Prediction - Reactive)
        print("\n--- PPO Agent (Without Prediction) ---")
        ppo_no_pred = SchedulerAgentV3(env_no_pred, verbose=1)
        model_path_nopred = self.policy_dir / "ppo_v3_no_pred.zip"
        if not model_path_nopred.is_file():
            print(f"Training PPO (Without Prediction) for {ppo_timesteps} timesteps...")
            ppo_no_pred.train(total_timesteps=ppo_timesteps, save_path=model_path_nopred, progress_bar=self.progress_bar)
        else:
            print("Loading pre-trained PPO model (Without Prediction)...")
            from sb3_contrib import MaskablePPO
            ppo_no_pred.model = MaskablePPO.load(model_path_nopred, env=ppo_no_pred.wrapped_env)
        self.results_group2['PPO (w/o Pred)'] = self._evaluate_agent(ppo_no_pred, env_no_pred, n_episodes)

        # 3. DQN Agent (Without Prediction - Reactive)
        print("\n--- DQN Agent (Without Prediction) ---")
        dqn_no_pred = DQNAgentV3(env_no_pred, verbose=1)
        model_path_dqn = self.policy_dir / "dqn_v3_no_pred.zip"
        if not model_path_dqn.is_file():
            print(f"Training DQN (Without Prediction) for {ppo_timesteps} timesteps...")
            dqn_no_pred.train(total_timesteps=ppo_timesteps, save_path=model_path_dqn, progress_bar=self.progress_bar)
        else:
            print("Loading pre-trained DQN model (Without Prediction)...")
            from stable_baselines3 import DQN
            dqn_no_pred.model = DQN.load(model_path_dqn, env=dqn_no_pred.env)
        self.results_group2['DQN (w/o Pred)'] = self._evaluate_agent(dqn_no_pred, env_no_pred, n_episodes)
        
        self._visualize_results(self.results_group2, 'group2_comparison.svg', '第 2 组: 强化学习基线对比 (主动式 vs 反应式)\nGroup 2: RL Baseline Comparison (Active vs Reactive)')
        self._save_results(self.results_group2, 'group2_results')
        self._print_summary(self.results_group2, 'Group 2 Summary')

    def run_comparison(self, n_episodes: int = 10, ppo_timesteps: int = Config.TOTAL_TIMESTEPS):
        """Run all comparisons sequentially"""
        self.run_group1_baselines(n_episodes, ppo_timesteps)
        self.run_group2_baselines(n_episodes, ppo_timesteps)
        
    def _evaluate_agent(self, agent, env, n_episodes: int) -> Dict:
        """Aggregate scheduling metrics and action counts across episodes."""
        if n_episodes < 1:
            raise ValueError("n_episodes must be at least 1")
        rewards = []
        times = []
        energies = []
        violations = [] # 超时数量
        completions = []
        action_stats = {'ASSIGN': 0, 'OFFLOAD': 0, 'RELOAD': 0, 'WAIT': 0, 'UNKNOWN': 0}
        
        for ep in range(n_episodes):
            if self.evaluation_seed is None:
                state, info = env.reset()
            else:
                # Reuse the same seed sequence across evaluated agents.
                state, info = env.reset(seed=self.evaluation_seed + ep)
            terminated = False
            truncated = False
            ep_reward = 0
            
            while not (terminated or truncated):
                # Use predict when available, with select_action for older agents.
                if hasattr(agent, 'predict'):
                    action = agent.predict(state, deterministic=True)
                else:
                    action = agent.select_action(state) # Fallback
                
                state, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                
                # Count absent or unrecognized action labels as UNKNOWN.
                atype = info.get('action_type', 'UNKNOWN')
                if atype not in action_stats: atype = 'UNKNOWN'
                action_stats[atype] += 1
            
            rewards.append(ep_reward)
            # 平均完成时间 & 总能耗
            # info在最后一步包含了该episode的累计信息? 
            # scheduling_env_v3 step info主要是当前步的
            # 我们需要env内部的统计
            times.append(env.current_time / max(1, env.completed_count)) # Elapsed episode seconds divided by at least one completion.
            energies.append(env.total_energy)
            violations.append(env.violate_count)
            completions.append(env.completed_count)
            
            print(f"Episode {ep+1}: Reward={ep_reward:.1f}, Energy={env.total_energy:.1f}J, Violate={env.violate_count}")
            
        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'mean_energy': np.mean(energies),
            'std_energy': np.std(energies),
            'mean_violations': np.mean(violations),
            'std_violations': np.std(violations),
            # Count episodes that completed no tasks.
            'episodes_without_completions': completions.count(0),
            'mean_completed': np.mean(completions),
            'std_completed': np.std(completions),
            'action_stats': action_stats
        }

    def _save_results(self, results_dict, prefix):
        """Export nested JSON and one CSV row per agent."""
        # Save JSON
        json_path = os.path.join(self.result_dir, f'{prefix}.json')
        # Convert numpy types
        def convert(o):
            if isinstance(o, np.integer): return int(o)
            if isinstance(o, np.floating): return float(o)
            if isinstance(o, np.ndarray): return o.tolist()
            return o
            
        with open(json_path, 'w') as f:
            json.dump(results_dict, f, indent=2, default=convert)
        
        # Save CSV
        rows = []
        for name, res in results_dict.items():
            row = {
                'Agent': name,
                'Reward': res['mean_reward'],
                'Reward Std': res.get('std_reward', np.nan),
                'Time(s)': res['mean_time'],
                'Time Std(s)': res.get('std_time', np.nan),
                'Energy(J)': res['mean_energy'],
                'Energy Std(J)': res.get('std_energy', np.nan),
                'Violations': res['mean_violations'],
                'Violations Std': res.get('std_violations', np.nan),
                'Completed': res.get('mean_completed', np.nan),
                'Episodes Without Completions': res.get('episodes_without_completions', np.nan),
                'Completed Std': res.get('std_completed', np.nan)
            }
            row.update(res['action_stats'])
            rows.append(row)
        
        pd.DataFrame(rows).to_csv(os.path.join(self.result_dir, f'{prefix}.csv'), index=False)

    def _visualize_results(self, results_dict, filename, override_title=None):
        print(f"\nGenerating visualizations for {filename}...")
        agents = list(results_dict.keys())
        metrics = ['mean_reward', 'mean_time', 'mean_energy', 'mean_violations']
        titles = ['平均总奖励\nAverage Total Reward', '完成时间 Time / $s$', '总能耗 Energy / $J$', '超时违规计数\nTimeout Violations']
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        if override_title:
             fig.suptitle(override_title, fontweight='bold', y=1.02)
        axes = axes.flatten()
        
        # Choose colors based on number of agents to ensure variety
        colors = plt.cm.tab10(np.linspace(0, 1, len(agents)))
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            values = [results_dict[a][metric] for a in agents]
            
            # Stanard deviation error bars
            std_metric = metric.replace('mean', 'std')
            errors = [results_dict[a].get(std_metric, 0) for a in agents]
            
            ax.bar(agents, values, yerr=errors, capsize=5, alpha=0.8, color=colors)
            ax.set_title(titles[i], fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            ax.tick_params(axis='x', rotation=15)
            
        plt.tight_layout()
        plt.savefig(os.path.join(self.result_dir, filename), format='svg', bbox_inches='tight')
        
        # Blank copy
        fig.suptitle('')
        for ax in fig.axes:
            ax.set_title('')
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            leg = ax.get_legend()
            if leg is not None: leg.remove()
        
        blank_filename = filename.replace('.svg', '_blank.svg')
        plt.savefig(os.path.join(self.result_dir, blank_filename), format='svg', bbox_inches='tight')
        plt.close()

    def _print_summary(self, results_dict, title):
        print("\n" + "="*70)
        print(f"SUMMARY - {title}")
        print("="*70)
        for agent in results_dict:
            r = results_dict[agent]
            print(f"\n[{agent}]")
            print(f"  Reward: {r['mean_reward']:.1f}")
            print(f"  Time:   {r['mean_time']:.2f}s")
            print(f"  Energy: {r['mean_energy']:.1f}J")
            print(f"  Violat: {r['mean_violations']:.1f}")
            print(f"  Actions: {r['action_stats']}")

class PredictionBaselineComparison:
    """
    预测基线对比实验: 比较 VMD-CNN-Attention-BiLSTM (所提模型) 与纯 LSTM, 纯 Bi-LSTM, ARIMA 的预测效果。
    """
    def __init__(self, data_path='workload_aggregated_60s.csv', result_dir='results/prediction_baselines',
                 model_path=None, *, arima_order: tuple[int, int, int] = (5, 1, 0)):
        self.data_path = data_path
        self.model_path = Path("models/best_model.h5" if model_path is None else model_path)
        self.model_required = model_path is not None
        if len(arima_order) != 3 or any(not isinstance(part, int) or part < 0 for part in arima_order):
            raise ValueError("arima_order must contain three non-negative integers (p, d, q)")
        self.arima_order = arima_order
        self.result_dir = result_dir
        os.makedirs(result_dir, exist_ok=True)
        self.results = {}
        
        # 配置参数 (与原预测模型一致)
        self.lookback = 20
        self.forecast_horizon = 1
        self.test_split = 0.2
        self.vmd_buffer_size = 500
        
        print("="*70)
        print("Prediction Baseline Comparison")
        print("="*70)

    def load_data(self):
        """加载用于深度学习和ARIMA的基础数据"""
        if not 0 < self.test_split < 1:
            raise ValueError("test_split must be between 0 and 1")
        if self.lookback < 1 or self.forecast_horizon < 1:
            raise ValueError("lookback and forecast_horizon must be positive")
        print("\n[Data] Loading and preprocessing dataset...")
        training = import_module("VMD-CNN-Attention-Bi-LSTM_train")
        config = training.Config()
        config.data_path = self.data_path
        full_data, frame = training.load_and_preprocess_data(config)
        
        split_idx = int(len(full_data) * (1 - self.test_split))
        self.train_raw = full_data[:split_idx]
        self.test_raw = full_data[split_idx:]
        self.test_windows = frame["time_window"].iloc[split_idx:].to_numpy()
        minimum = self.lookback + self.forecast_horizon
        # Keras validation_split needs at least two training sequences.
        if len(self.train_raw) < minimum + 1:
            raise ValueError(f"Training data must have at least {minimum + 1} workload rows")
        if len(self.test_raw) < self.forecast_horizon:
            raise ValueError(f"Test data must have at least {self.forecast_horizon} workload rows")
        
        # 对于纯 LSTM 和 BiLSTM，我们需要归一化
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        # 扩展维度进行归一化
        train_scaled = self.scaler.fit_transform(self.train_raw.reshape(-1, 1)).flatten()
        test_scaled = self.scaler.transform(self.test_raw.reshape(-1, 1)).flatten()
        
        # 创建序列 (X, y)
        self.X_train, self.y_train = self._create_sequences(train_scaled)
        # 测试集的序列需要包含训练集最后部分作为 lookback
        test_input_scaled = np.concatenate([train_scaled[-self.lookback:], test_scaled])
        self.X_test, self.y_test = self._create_sequences(test_input_scaled)
        
        # The first target is horizon - 1 samples into the test split.
        self.y_true = self.test_raw[self.forecast_horizon - 1:]
        print(f"  Train samples: {len(self.X_train)}, Test samples: {len(self.X_test)}")

    def _create_sequences(self, data):
        X, y = [], []
        for i in range(len(data) - self.lookback - self.forecast_horizon + 1):
            X.append(data[i:(i + self.lookback)])
            y.append(data[i + self.lookback + self.forecast_horizon - 1])
        return np.array(X), np.array(y)

    def _calculate_metrics(self, y_true, y_pred, model_name):
        targets = np.asarray(y_true)
        estimates = np.asarray(y_pred)
        if targets.ndim == 2 and targets.shape[1] == 1:
            targets = targets[:, 0]
        if estimates.ndim == 2 and estimates.shape[1] == 1:
            estimates = estimates[:, 0]
        if targets.ndim != 1 or estimates.ndim != 1:
            raise ValueError("Baseline metrics require single-output forecasts")
        mse = mean_squared_error(targets, estimates)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(targets, estimates)
        # MAPE excludes zero targets and is undefined if every target is zero.
        mask = targets != 0
        mape = float("nan")
        if mask.any():
            mape = np.mean(np.abs((targets[mask] - estimates[mask]) / targets[mask])) * 100
        
        self.results[model_name] = {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
        print(f"[{model_name}] RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.2f}%")
        return y_pred

    def run_persistence(self):
        """Forecast with the observed workload one forecast horizon earlier."""
        history = np.concatenate((self.train_raw[-self.forecast_horizon:], self.test_raw))
        self.predictions_persistence = history[:len(self.test_raw)]
        self._calculate_metrics(self.test_raw, self.predictions_persistence, "Persistence")

    def run_arima(self):
        print("\n--- Training & Evaluating ARIMA ---")
        # ARIMA 通常不需要归一化, 我们直接使用 raw 数据
        # 这里为了简化，我们仅对测试集进行预测
        # Fit once on the training segment and forecast the full test segment.
        print("  Fitting ARIMA (this might take a moment)...")
        # 选择一个简单的 ARIMA 配置
        model = ARIMA(self.train_raw, order=self.arima_order)
        model_fit = model.fit()
        start = len(self.train_raw)
        end = start + len(self.test_raw) - 1
        predictions = model_fit.predict(start=start, end=end, dynamic=False)
        
        self.predictions_arima = predictions
        self._calculate_metrics(self.test_raw, predictions, 'ARIMA')

    def _build_train_dl_model(self, model_type):
        """构建和训练深度学习基线模型 (LSTM / BiLSTM)"""
        model = Sequential([Input(shape=(self.lookback, 1))])
        if model_type == 'LSTM':
            model.add(LSTM(64, activation='relu'))
        elif model_type == 'Bi-LSTM':
            model.add(Bidirectional(LSTM(64, activation='relu')))
        else:
            raise ValueError(f"Unknown recurrent baseline: {model_type}")
            
        model.add(Dense(32, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(1))
        
        model.compile(optimizer='adam', loss='mse')
        
        X_tr = self.X_train.reshape((self.X_train.shape[0], self.X_train.shape[1], 1))
        
        es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        print(f"  Training {model_type}...")
        model.fit(X_tr, self.y_train, epochs=50, batch_size=32, validation_split=0.2, callbacks=[es], verbose=0)
        
        return model

    def run_dl_baselines(self):
        # 准备数据维度
        X_te = self.X_test.reshape((self.X_test.shape[0], self.X_test.shape[1], 1))
        
        # 1. Pure LSTM
        print("\n--- Training & Evaluating Pure LSTM ---")
        lstm_model = self._build_train_dl_model('LSTM')
        preds_scaled = lstm_model.predict(X_te, verbose=0)
        preds = self.scaler.inverse_transform(preds_scaled).flatten()
        self.predictions_lstm = preds
        self._calculate_metrics(self.y_true, preds, 'Pure LSTM')
        
        # 2. Pure Bi-LSTM
        print("\n--- Training & Evaluating Pure Bi-LSTM ---")
        bilstm_model = self._build_train_dl_model('Bi-LSTM')
        preds_scaled = bilstm_model.predict(X_te, verbose=0)
        preds = self.scaler.inverse_transform(preds_scaled).flatten()
        self.predictions_bilstm = preds
        self._calculate_metrics(self.y_true, preds, 'Pure Bi-LSTM')

    def run_proposed_model(self):
        model_name = 'Proposed (VMD-CNN-Att-BiLSTM)'
        self.results.pop(model_name, None)
        self.predictions_proposed = []
        print("\n--- Evaluating Proposed Model (VMD-CNN-Attention-BiLSTM) ---")
        model_path = self.model_path
        if not model_path.is_file():
            if self.model_required:
                raise FileNotFoundError(f"Model file not found: {model_path}")
            print(f"  Model file not found: {model_path}")
            return

        vmd_train = import_module("VMD-CNN-Attention-Bi-LSTM_train")
        from tensorflow import keras
        from predictor import AttentionLayer

        model = keras.models.load_model(
            model_path, custom_objects={'AttentionLayer': AttentionLayer}, compile=False
        )
        print("  Recreating VMD sequences for the held-out test data...")
        cfg = vmd_train.Config()
        cfg.data_path = self.data_path
        cfg.test_split = self.test_split
        cfg.lookback = self.lookback
        cfg.forecast_horizon = self.forecast_horizon
        cfg.vmd_buffer_size = self.vmd_buffer_size
        _, frame = vmd_train.load_and_preprocess_data(cfg)
        decomposed = vmd_train.process_vmd_secure(frame, cfg)
        _, _, inputs, targets, _ = vmd_train.prepare_sequences_and_normalize(*decomposed, cfg)
        predictions = model.predict(inputs, verbose=0)
        self._calculate_metrics(targets, predictions, model_name)
        self.predictions_proposed = np.asarray(predictions).reshape(-1)

    def visualize_and_save(self):
        if not self.results:
            return
            
        print("\nGenerating prediction comparison visualizations...")
        models = list(self.results.keys())
        rmse = [self.results[m]['RMSE'] for m in models]
        mae = [self.results[m]['MAE'] for m in models]
        mape = np.asarray([self.results[m]['MAPE'] for m in models], dtype=float)
        defined_mape = np.isfinite(mape)
        
        # Save CSV
        df_res = pd.DataFrame(self.results).T
        df_res.index.name = 'Model'
        df_res.to_csv(os.path.join(self.result_dir, 'prediction_metrics.csv'))
        
        # Plot Bar Chart
        x = np.arange(len(models))
        width = 0.25
        
        fig, ax1 = plt.subplots(figsize=(16, 12))
        
        rects1 = ax1.bar(x - width, rmse, width, label='RMSE 均方根误差 Root Mean Square Error', color='#3498db')
        rects2 = ax1.bar(x, mae, width, label='MAE 平均绝对误差 Mean Absolute Error', color='#2ecc71')
        
        ax1.set_ylabel('RMSE / MAE')
        ax1.set_title('预测性能基线对比\nPrediction Performance Baseline Comparison', fontweight='bold', pad=30)
        ax1.set_xticks(x)
        ax1.set_xticklabels(models, rotation=15)
        
        # 增加 ylim 避免 text 顶到边界
        max_val1 = max(max(rmse), max(mae)) or 1.0
        ax1.set_ylim(0, max_val1 * 1.4)
        
        # MAPE on secondary y-axis
        ax2 = ax1.twinx()
        rects3 = ax2.bar(x[defined_mape] + width, mape[defined_mape], width, label='MAPE 平均绝对百分比误差 Mean Absolute Percentage Error', color='#e74c3c')
        ax2.set_ylabel('MAPE / %')
        
        max_val2 = mape[defined_mape].max(initial=0.0) or 1.0
        ax2.set_ylim(0, max_val2 * 1.4)
        
        # 合并图例放到图的外面下方
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=1)
        
        def autolabel(rects, ax):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.2f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom')
                            
        autolabel(rects1, ax1)
        autolabel(rects2, ax1)
        autolabel(rects3, ax2)
        
        fig.tight_layout()
        plt.savefig(os.path.join(self.result_dir, 'prediction_comparison.svg'), format='svg', bbox_inches='tight')
        
        # Blank copy
        fig.suptitle('')
        for ax in fig.axes:
            ax.set_title('')
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            leg = ax.get_legend()
            if leg is not None: leg.remove()
            for ann in ax.texts:
                ann.set_visible(False)
                
        plt.savefig(os.path.join(self.result_dir, 'prediction_comparison_blank.svg'), format='svg', bbox_inches='tight')
        plt.close()
        
        # --------------- New: Plot Time-Series Line Chart ---------------
        fig2, ax = plt.subplots(figsize=(18, 10))
        
        # Forecasts can cover different suffixes of the held-out test data.
        series = [
            (self.test_raw, '1-真实负载 True Workload', 'black'),
            (getattr(self, 'predictions_arima', []), '2-ARIMA', 'C0'),
            (getattr(self, 'predictions_lstm', []), '3-LSTM', 'C1'),
            (getattr(self, 'predictions_bilstm', []), '4-BiLSTM', 'C2'),
            (getattr(self, 'predictions_proposed', []), '5-VMD-CNN-Att-BiLSTM', 'red'),
            (getattr(self, 'predictions_persistence', []), '6-Persistence', 'C3'),
        ]
        test_size = len(self.test_raw)
        windows = getattr(self, "test_windows", np.arange(test_size))
        # Keep all test windows, leaving blanks where a model has no forecast.
        forecasts = pd.DataFrame({"time_window": windows})
        for values, label, color in series:
            if not len(values):
                continue
            x_axis = np.arange(test_size - len(values), test_size)
            ax.plot(x_axis, values, label=label, color=color, linewidth=1.0)
            ax.text(x_axis[-1], values[-1], label[0], color=color)
            forecasts[label.split("-", 1)[1]] = pd.Series(values, index=x_axis)
        forecasts.to_csv(Path(self.result_dir) / "prediction_timeseries.csv", index=False)

        ax.set_xlabel('时间序列窗口\nTime Series Window')
        ax.set_ylabel('归一化工作负载\nNormalized Workload')
        ax.set_title('各模型预测值对比真实负载\nPrediction vs True Workload', pad=20)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
        ax.grid(True, alpha=0.3)
        
        # 放大一个局部区域放旁边或者只存这一张，这里我们存一张整体的
        fig2.tight_layout()
        plt.savefig(os.path.join(self.result_dir, 'prediction_timeseries.svg'), format='svg', bbox_inches='tight')
        
        # Blank copy
        fig2.suptitle('')
        for ax in fig2.axes:
            ax.set_title('')
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            leg = ax.get_legend()
            if leg is not None: leg.remove()
            for ann in ax.texts:
                ann.set_visible(False)
                
        plt.savefig(os.path.join(self.result_dir, 'prediction_timeseries_blank.svg'), format='svg', bbox_inches='tight')
        plt.close(fig2)
        
        print(f"Metrics and plots saved to {self.result_dir}")

    def run_all(self):
        self.load_data()
        self.run_persistence()
        self.run_arima()
        self.run_dl_baselines()
        self.run_proposed_model()
        self.visualize_and_save()

def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a V3 baseline comparison.")
    parser.add_argument(
        "--experiment",
        choices=("scheduling", "group1", "group2", "prediction"),
        default="scheduling",
        help="Comparison to run (default: scheduling, which runs both scheduling groups).",
    )
    parser.add_argument("--data", help="Workload CSV used only with --experiment prediction (default: workload_aggregated_60s.csv).")
    parser.add_argument("--model", help="Keras checkpoint for the prediction comparison (default: models/best_model.h5).")
    parser.add_argument("--episodes", type=int, help="Positive number of evaluation episodes per scheduling policy (default: 5).")
    parser.add_argument("--timesteps", type=int, help="Positive number of environment steps for training an uncached scheduling policy (default: 20000).")
    parser.add_argument("--result-dir", help="Directory for figures and exported results (default: results/prediction_baselines for prediction, results/scheduling_results_v3 for scheduling).")
    parser.add_argument("--evaluation-seed", type=int, help="Non-negative base seed for scheduling task arrivals; episode i uses seed + i (default: unseeded).")
    parser.add_argument("--policy-dir", help="Directory for scheduling policy checkpoints (default: models).")
    parser.add_argument("--no-progress", action="store_true", help="Disable training progress bars (scheduling experiments only).")
    args = parser.parse_args(argv)
    if args.no_progress and args.experiment == "prediction":
        parser.error("--no-progress applies only to scheduling experiments")
    if args.policy_dir is not None and args.experiment == "prediction":
        parser.error("--policy-dir applies only to scheduling experiments")
    if args.evaluation_seed is not None:
        if args.experiment == "prediction":
            parser.error("--evaluation-seed applies only to scheduling experiments")
        if args.evaluation_seed < 0:
            parser.error("--evaluation-seed must be non-negative")
    scheduling_options = {"--episodes": args.episodes, "--timesteps": args.timesteps}
    for flag, value in scheduling_options.items():
        if value is not None and value < 1:
            parser.error(f"{flag} must be at least 1")
        if value is not None and args.experiment == "prediction":
            parser.error(f"{flag} applies only to scheduling experiments")
    experiment = args.experiment
    if experiment != "prediction":
        for flag, value in (("--data", args.data), ("--model", args.model)):
            if value is not None:
                parser.error(f"{flag} requires --experiment prediction")

    options = {}
    if args.result_dir is not None:
        options["result_dir"] = args.result_dir
    if experiment == "prediction":
        if args.data is not None:
            options["data_path"] = args.data
        if args.model is not None:
            if not Path(args.model).is_file():
                parser.error(f"--model file does not exist: {args.model}")
            options["model_path"] = args.model
        PredictionBaselineComparison(**options).run_all()
    else:
        if args.evaluation_seed is not None:
            options["evaluation_seed"] = args.evaluation_seed
        if args.policy_dir is not None:
            options["policy_dir"] = args.policy_dir
        if args.no_progress:
            options["progress_bar"] = False
        comparison = BaselineComparisonV3(**options)
        episodes = args.episodes if args.episodes is not None else 5
        timesteps = args.timesteps if args.timesteps is not None else 20000
        if experiment in ("scheduling", "group1"):
            comparison.run_group1_baselines(n_episodes=episodes, ppo_timesteps=timesteps)
        if experiment in ("scheduling", "group2"):
            comparison.run_group2_baselines(n_episodes=episodes, ppo_timesteps=timesteps)

    print("\n[OK] Experiments completed!")


if __name__ == "__main__":
    main()

