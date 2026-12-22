"""
配置文件 (Configuration)
存储框架的所有配置参数
"""

import os


class Config:
    """框架配置类"""
    
    # ========== 路径配置 ==========
    # Resolve default paths relative to this module so they are independent of the working directory.
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    RESULT_DIR = os.path.join(BASE_DIR, 'results')
    DATA_DIR = BASE_DIR
    
    # 模型文件
    PREDICTION_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.h5')
    SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
    SCHEDULER_POLICY_PATH = os.path.join(MODEL_DIR, 'scheduler_policy')
    
    # 数据文件
    TASK_DATA_PATH = os.path.join(DATA_DIR, 'PCSF_Wheat_Alibaba_Dataset_process.csv')
    WORKLOAD_DATA_PATH = os.path.join(DATA_DIR, 'workload_aggregated_60s.csv')
    
    # ========== 预测模块配置 ==========
    # VMD参数
    VMD_ALPHA = 2000  # Bandwidth penalty for the decomposed modes.
    VMD_TAU = 0  # Dual ascent step size used by VMD.
    VMD_K = 5  # Number of modes produced by VMD.
    VMD_DC = 0  # Set to 1 to keep the first mode centered at zero frequency.
    VMD_INIT = 1  # Initialize mode center frequencies uniformly.
    VMD_TOL = 1e-7  # Convergence tolerance for the VMD iterations.
    
    # 时间窗口
    LOOKBACK = 20  # Number of historical workload samples per model input.
    FORECAST_HORIZON = 1  # Number of workload windows ahead to predict.
    VMD_BUFFER_SIZE = 500  # Extra history used by VMD before selecting the input window.
    
    # ========== 调度环境配置 ==========
    # 节点配置（基于P100）
    NODE_CAPACITIES = [
        4650.0,   # Node 0: 0.5x P100 (Local)
        9300.0,   # Node 1: 1.0x P100 (Local)
        9300.0,   # Node 2: 1.0x P100 (Local)
        13950.0   # Node 3: 1.5x P100 (Cloud)
    ]
    
    # 网络带宽（MB/s）
    NODE_BANDWIDTHS = [
        float('inf'),  # Node 0: Local (无限带宽)
        float('inf'),  # Node 1: Local
        float('inf'),  # Node 2: Local
        0.625          # Node 3: Cloud (5 Mbps = 0.625 MB/s)
    ]
    
    # 环境参数
    MAX_QUEUE_LENGTH = 10
    MAX_TIME_HORIZON = 1000
    
    # 奖励函数
    BASE_REWARD = 10.0
    MAX_TIME = 100.0  # 预期最大完成时间（秒）
    
    # ========== 能耗配置 ==========
    # 节点功耗 (W)
    # Node 0: 0.5x P100 -> 125W (Idle: 75W)
    # Node 1: 1.0x P100 -> 250W (Idle: 150W)
    # Node 2: 1.0x P100 -> 250W (Idle: 150W)
    # Node 3: 1.5x P100 -> 375W (Idle: 225W)
    BASE_POWER = [125.0, 250.0, 250.0, 375.0]
    IDLE_POWER = [75.0, 150.0, 150.0, 225.0]
    NETWORK_POWER = 50.0  # 云端传输额外功耗
    
    # 能耗归一化基准（焦耳），等于最大节点功率乘以 60 秒。
    MAX_ENERGY_PER_TASK = 375.0 * 60.0
    
    # ========== DRL代理配置 ==========
    # PPO参数
    LEARNING_RATE = 3e-4
    N_STEPS = 2048  # Rollout steps collected per environment before a PPO update.
    BATCH_SIZE = 64  # Minibatch size for PPO updates.
    N_EPOCHS = 10  # Optimization passes over each PPO rollout.
    GAMMA = 0.99  # Discount factor for future PPO rewards.
    GAE_LAMBDA = 0.95  # Generalized advantage estimation decay.
    CLIP_RANGE = 0.2  # PPO policy probability-ratio clipping range.
    ENT_COEF = 0.05  # 增加熵系数，鼓励探索
    VF_COEF = 0.5  # Value loss weight in the PPO objective.
    MAX_GRAD_NORM = 0.5  # Maximum gradient norm used for clipping.
    
    # 训练参数
    TOTAL_TIMESTEPS = 50000  # 增加训练步数
    SAVE_FREQ = 10000
    
    # 评估参数
    N_EVAL_EPISODES = 10
    
    # ========== 实验配置 ==========
    # 任务集大小
    N_TRAIN_TASKS =1000
    N_TEST_TASKS = 200
    
    # 随机种子
    RANDOM_SEED = 42
    
    # 设备
    DEVICE = 'auto'  # 'auto', 'cpu', 'cuda'
    
    # 详细程度
    VERBOSE = 1
    
    @classmethod
    def create_directories(cls):
        """创建必要的目录"""
        os.makedirs(cls.MODEL_DIR, exist_ok=True)
        os.makedirs(cls.RESULT_DIR, exist_ok=True)
        os.makedirs(os.path.join(cls.RESULT_DIR, 'scheduling_results'), exist_ok=True)
        os.makedirs(os.path.join(cls.RESULT_DIR, 'tensorboard'), exist_ok=True)
        print("[OK] Directories created")
    
    @classmethod
    def print_config(cls):
        """打印配置信息"""
        print("\n" + "="*70)
        print(" "*20 + "框架配置")
        print("="*70)
        print(f"\n【节点配置】")
        print(f"  节点数量: {len(cls.NODE_CAPACITIES)}")
        print(f"  容量 (GFLOPs): {cls.NODE_CAPACITIES}")
        print(f"  带宽 (MB/s): {cls.NODE_BANDWIDTHS}")
        print(f"\n【训练配置】")
        print(f"  总步数: {cls.TOTAL_TIMESTEPS}")
        print(f"  学习率: {cls.LEARNING_RATE}")
        print(f"  批量大小: {cls.BATCH_SIZE}")
        print(f"\n【数据配置】")
        print(f"  训练任务数: {cls.N_TRAIN_TASKS}")
        print(f"  测试任务数: {cls.N_TEST_TASKS}")
        print("="*70 + "\n")


if __name__ == "__main__":
    """测试配置"""
    Config.print_config()
    Config.create_directories()
