"""
VMD-CNN-Attention-BiLSTM 预测模型训练脚本
用于算力需求预测
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
from vmdpy import VMD

# ========== 配置参数 ==========
class Config:
    # 数据参数
    data_path = 'workload_aggregated_60s.csv'
    target_column = 'normalized_workload'  # 或者使用 'Task_Workload(GFLOPs)'
    
    # VMD参数
    vmd_alpha = 2000       # VMD penalty factor
    vmd_tau = 0            # noise-tolerance
    vmd_K = 5              # 分解模态数
    vmd_DC = 0             # no DC part imposed
    vmd_init = 1           # initialize omegas uniformly
    vmd_tol = 1e-7         # tolerance for convergence
    
    # 时间窗口参数
    lookback = 20          # 使用过去20个时间步作为输入
    forecast_horizon = 1   # 预测未来1个时间步
    
    # CNN参数
    cnn_filters = 64
    cnn_kernel_size = 3
    
    # Attention参数
    attention_units = 64
    
    # BiLSTM参数
    lstm_units = 128
    lstm_dropout = 0.2
    
    # 训练参数
    batch_size = 32
    epochs = 100
    random_seed = 42
    learning_rate = 0.001
    validation_split = 0.2
    test_split = 0.2
    
    # 其他参数
    model_save_path = 'models'
    result_save_path = 'results'
    vmd_buffer_size = 500


# ========== 数据加载与预处理 ==========
def load_and_preprocess_data(config):
    """
    加载并预处理数据
    """
    print("正在加载数据...")
    df = pd.read_csv(config.data_path)
    required = {"time_window", config.target_column}
    missing = sorted(required.difference(df.columns))
    if missing:
        names = ", ".join(missing)
        raise ValueError(f"{config.data_path}: missing CSV columns: {names}")
    windows = df["time_window"]
    if windows.isna().any() or windows.astype(str).str.strip().eq("").any():
        raise ValueError(f"{config.data_path}: time_window values must be present")
    df[config.target_column] = pd.to_numeric(df[config.target_column], errors="raise")
    values = df[config.target_column].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{config.data_path}: workload values must be finite")
    
    # 按时间窗口排序
    df = df.sort_values('time_window').reset_index(drop=True)
    
    # 创建连续的时间步索引（0, 1, 2, 3...）
    df['timestep'] = range(len(df))
    
    print(f"数据形状: {df.shape}")
    print(f"时间范围: {df['time_window'].min()} - {df['time_window'].max()}")
    
    # 提取目标变量
    data = df[config.target_column].values
    
    return data, df


# ========== VMD分解 ==========
def perform_vmd_core(data, config):
    """
    纯粹的 VMD 计算逻辑，不含可视化和切分
    """
    alpha = config.vmd_alpha
    tau = config.vmd_tau
    K = config.vmd_K
    DC = config.vmd_DC
    init = config.vmd_init
    tol = config.vmd_tol
    
    # 执行VMD分解
    # u shape: (K, N)
    sample_count = len(data)
    # vmdpy discards the last sample of an odd-length series.
    signal = np.pad(data, (0, sample_count % 2), mode="edge")
    modes, _, _ = VMD(signal, alpha, tau, K, DC, init, tol)
    return modes[:, :sample_count]


def process_vmd_secure(df, config):
    """
    方案一：防泄露分割 + 缓冲重叠处理
    """
    print("\n正在执行防泄露 VMD 处理流程...")
    
    # 1. 划分原始数据 (按时间顺序切分)
    full_data = df[config.target_column].values
    split_idx = int(len(full_data) * (1 - config.test_split))
    
    # Hold out the latest observations for test evaluation.
    train_raw = full_data[:split_idx]
    test_raw = full_data[split_idx:]
    
    print(f"原始数据划分: 训练集 {len(train_raw)}, 测试集 {len(test_raw)}")
    
    buffer_size = config.vmd_buffer_size
    if buffer_size < 0:
        raise ValueError("vmd_buffer_size must be non-negative")
    if len(train_raw) < buffer_size:
        raise ValueError("训练集数据量太少，无法提供足够的 VMD 缓冲！")

    first_target = config.lookback + config.forecast_horizon - 1
    if len(train_raw) <= first_target or len(test_raw) <= first_target:
        raise ValueError("Training and test splits must each contain a complete forecasting window")

    # 2. 处理训练集 (Train Set)
    print("正在分解训练集...")
    train_imfs = perform_vmd_core(train_raw, config) # Shape: (K, N_train)
    
    # 3. 处理测试集 (Test Set) - 关键步骤：带 Buffer
    print(f"正在分解测试集 (使用前 {config.vmd_buffer_size} 个点作为缓冲)...")
    
    # 拼接：Train末尾 + Test全部
    buffer_data = train_raw[len(train_raw) - buffer_size:]
    test_input_with_buffer = np.concatenate([buffer_data, test_raw])
    
    # 分解拼接后的数据
    test_imfs_with_buffer = perform_vmd_core(test_input_with_buffer, config)
    
    # 截断：去除前面的 buffer 部分，只保留属于测试集的时间段
    test_imfs = test_imfs_with_buffer[:, buffer_size:]
    
    print(f"训练集 IMF 形状: {train_imfs.shape}")
    print(f"测试集 IMF 形状: {test_imfs.shape} (已去除 Buffer 影响)")
    
    return train_imfs, test_imfs, train_raw, test_raw


# ========== 创建时间序列数据集 ==========
def create_sequences(data, lookback, forecast_horizon):
    """
    创建历史窗口及其结束后第 forecast_horizon 步的预测目标。
    """
    data = np.asarray(data)
    if data.ndim < 1:
        raise ValueError("Expected a workload sequence")
    if lookback < 1 or forecast_horizon < 1:
        raise ValueError("lookback and forecast_horizon must be positive")
    # Preserve feature dimensions even when no full window fits.
    if len(data) < lookback + forecast_horizon:
        return np.empty((0, lookback, *data.shape[1:]), dtype=data.dtype), data[:0]

    X, y = [], []
    for i in range(len(data) - lookback - forecast_horizon + 1):
        X.append(data[i:(i + lookback)])
        y.append(data[i + lookback + forecast_horizon - 1])
    
    return np.array(X), np.array(y)


def create_dataset_from_imfs(imfs_scaled, raw_target, config):
    """
    辅助函数：根据 IMF 特征和原始目标值创建序列
    imfs_scaled: (N, K) - 已归一化的特征
    raw_target: (N,) - 原始目标值
    """
    X, y = [], []
    lookback = config.lookback
    horizon = config.forecast_horizon
    
    imfs_scaled = np.asarray(imfs_scaled)
    raw_target = np.asarray(raw_target)
    if imfs_scaled.ndim != 2 or raw_target.ndim != 1:
        raise ValueError("Expected a two-dimensional IMF array and a one-dimensional target")
    if len(imfs_scaled) != len(raw_target):
        raise ValueError("IMF features and targets must have the same number of rows")
    if lookback < 1 or horizon < 1:
        raise ValueError("lookback and forecast_horizon must be positive")
    if len(imfs_scaled) < lookback + horizon:
        return np.empty((0, lookback, imfs_scaled.shape[1]), dtype=imfs_scaled.dtype), raw_target[:0]
    
    for i in range(len(imfs_scaled) - lookback - horizon + 1):
        # 特征：过去 lookback 个时间步的所有 IMF 分量
        X.append(imfs_scaled[i : (i + lookback), :])
        
        # 目标：未来第 horizon 个时间步的原始值
        # 注意：这里直接使用 raw_target，而不是 IMF 求和
        y.append(raw_target[i + lookback + horizon - 1])
        
    return np.array(X), np.array(y)

def prepare_sequences_and_normalize(train_imfs, test_imfs, train_raw, test_raw, config):
    """
    归一化并创建最终的 X, y 数据集
    """
    print("\n正在进行归一化和序列构建...")
    
    # 1. 维度转置 (K, N) -> (N, K) 以适配 MinMaxScaler
    train_imfs_T = train_imfs.T
    test_imfs_T = test_imfs.T
    
    # 在训练段拟合归一化器，此时还未从训练段划出验证集。
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_imfs_scaled = scaler.fit_transform(train_imfs_T)
    test_imfs_scaled = scaler.transform(test_imfs_T) # 使用训练集的参数转换测试集
    
    print("归一化完成 (Scaler fit on Train only)")
    
    # 3. 创建时间序列数据集
    # 训练部分 (包含后续用于 split 出验证集的部分)
    X_train_full, y_train_full = create_dataset_from_imfs(train_imfs_scaled, train_raw, config)
    
    # 测试部分
    X_test, y_test = create_dataset_from_imfs(test_imfs_scaled, test_raw, config)
    
    return X_train_full, y_train_full, X_test, y_test, scaler


# ========== 注意力机制 ==========
class AttentionLayer(layers.Layer):
    """
    自定义注意力层
    """
    def __init__(self, units, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_context',
            shape=(self.units,),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
        
    def call(self, x):
        # x shape: (batch_size, time_steps, features)
        
        # 计算注意力分数
        uit = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        ait = tf.tensordot(uit, self.u, axes=1)
        
        # Softmax归一化
        attention_weights = tf.nn.softmax(ait, axis=1)
        attention_weights = tf.expand_dims(attention_weights, -1)
        
        # 加权求和
        weighted_input = x * attention_weights
        output = tf.reduce_sum(weighted_input, axis=1)
        
        return output
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


# ========== 构建VMD-CNN-Attention-BiLSTM模型 ==========
def build_model(config, input_shape):
    """
    构建VMD-CNN-Attention-BiLSTM模型 (完整版)
    
    架构:
    1. 输入: (batch_size, lookback, K) - K个VMD分量
    2. 1D CNN层: 提取局部特征
    3. BiLSTM层: 捕获时序依赖
    4. Attention层: 关注重要时间步
    5. 全连接层: 输出预测
    """
    return build_ablation_model(config, input_shape, ablation_type='full')


def build_ablation_model(config, input_shape, ablation_type='full'):
    """
    构建消融实验模型变体
    
    Args:
        config: 配置对象
        input_shape: (lookback, features) 输入形状
        ablation_type: 'full' | 'no_vmd' | 'no_attention'
            - 'full': VMD + CNN + BiLSTM + Attention (完整)
            - 'no_vmd': CNN + BiLSTM + Attention (无VMD，输入为1维原始序列)
            - 'no_attention': VMD + CNN + BiLSTM (去掉Attention，用GlobalAveragePooling1D替代)
    
    Returns:
        model: 编译好的 Keras 模型
    """
    model_name_map = {
        'full': 'VMD_CNN_Attention_BiLSTM',
        'no_vmd': 'CNN_Attention_BiLSTM',
        'no_attention': 'VMD_CNN_BiLSTM'
    }
    if ablation_type not in model_name_map:
        raise ValueError(f"Unknown ablation variant: {ablation_type}")
    model_name = model_name_map[ablation_type]
    
    print(f"\n正在构建模型 [{ablation_type}]: {model_name} ...")
    
    inputs = keras.Input(shape=input_shape, name='input')
    
    # ======== 共享骨干: CNN + BiLSTM ========
    # 1D CNN层 - 提取局部特征
    x = layers.Conv1D(
        filters=config.cnn_filters,
        kernel_size=config.cnn_kernel_size,
        padding='same',
        activation='relu',
        name='cnn_1'
    )(inputs)
    
    x = layers.BatchNormalization(name='bn_1')(x)
    
    x = layers.Conv1D(
        filters=config.cnn_filters,
        kernel_size=config.cnn_kernel_size,
        padding='same',
        activation='relu',
        name='cnn_2'
    )(x)
    
    x = layers.BatchNormalization(name='bn_2')(x)
    
    # BiLSTM层 - 捕获双向时序依赖
    x = layers.Bidirectional(
        layers.LSTM(
            config.lstm_units,
            return_sequences=True,
            dropout=config.lstm_dropout,
            name='lstm_1'
        ),
        name='bilstm_1'
    )(x)
    
    x = layers.Bidirectional(
        layers.LSTM(
            config.lstm_units // 2,
            return_sequences=True,
            dropout=config.lstm_dropout,
            name='lstm_2'
        ),
        name='bilstm_2'
    )(x)
    
    # ======== 消融分支: Attention vs 无Attention ========
    if ablation_type == 'no_attention':
        # 去掉 AttentionLayer，用 GlobalAveragePooling1D 做时间维压缩
        x = layers.GlobalAveragePooling1D(name='global_avg_pool')(x)
    else:
        # full / no_vmd: 保留 Attention 层
        x = AttentionLayer(config.attention_units, name='attention')(x)
    
    # ======== 共享头部: Dense ========
    x = layers.Dense(64, activation='relu', name='fc_1')(x)
    x = layers.Dropout(0.2, name='dropout_1')(x)
    
    x = layers.Dense(32, activation='relu', name='fc_2')(x)
    x = layers.Dropout(0.2, name='dropout_2')(x)
    
    # 输出层
    outputs = layers.Dense(1, name='output')(x)
    
    # 创建模型
    model = Model(inputs=inputs, outputs=outputs, name=model_name)
    
    # 编译模型
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    print("\n模型结构:")
    model.summary()
    
    return model


# ========== 训练模型 ==========
def train_model(model, X_train, y_train, X_val, y_val, config):
    """
    训练模型
    """
    print("\n开始训练模型...")
    
    # 创建模型保存目录
    os.makedirs(config.model_save_path, exist_ok=True)
    
    # 回调函数
    callbacks = [
        # 保存验证集损失最低的检查点。
        keras.callbacks.ModelCheckpoint(
            filepath=f'{config.model_save_path}/best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        # 早停后恢复验证集损失最低的权重。
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        # 学习率衰减
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        # TensorBoard
        keras.callbacks.TensorBoard(
            log_dir=f'{config.result_save_path}/logs',
            histogram_freq=1
        )
    ]
    
    # 训练
    history = model.fit(
        X_train, y_train,
        batch_size=config.batch_size,
        epochs=config.epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    return history


# ========== 评估模型 ==========
def evaluate_model(model, X_test, y_test, config):
    """
    评估模型性能
    """
    print("\n正在评估模型...")
    
    # 预测
    y_test = np.asarray(y_test)
    y_pred = np.asarray(model.predict(X_test, verbose=0))
    if y_test.ndim == 2 and y_test.shape[1] == 1:
        y_test = y_test[:, 0]
    if y_pred.ndim == 2 and y_pred.shape[1] == 1:
        y_pred = y_pred[:, 0]
    if y_test.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Forecast evaluation requires a single output per sample")
    
    # 计算评估指标
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # 计算MAPE (避免除零)
    mask = y_test != 0
    mape = float("nan")
    if mask.any():
        mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
    
    print("\n" + "="*50)
    print("模型评估结果:")
    print("="*50)
    print(f"MSE  (均方误差):        {mse:.6f}")
    print(f"RMSE (均方根误差):      {rmse:.6f}")
    print(f"MAE  (平均绝对误差):    {mae:.6f}")
    print(f"R^2   (决定系数):        {r2:.6f}")
    print(f"MAPE (平均绝对百分比误差): {mape:.2f}%")
    print("="*50)
    
    return y_pred, {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }


# ========== 可视化结果 ==========
def visualize_results(history, y_test, y_pred, config):
    """
    可视化训练历史和预测结果
    """
    print("\n正在生成可视化结果...")
    os.makedirs(config.result_save_path, exist_ok=True)
    
    # 1. 训练历史
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss曲线
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # MAE曲线
    axes[1].plot(history.history['mae'], label='Train MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Val MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('Training and Validation MAE', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{config.result_save_path}/training_history.png', dpi=300, bbox_inches='tight')
    print(f"训练历史已保存到 {config.result_save_path}/training_history.png")
    plt.close()
    
    # 2. 预测结果对比
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # 完整预测对比
    axes[0].plot(y_test, label='True Values', linewidth=2, alpha=0.7)
    axes[0].plot(y_pred, label='Predictions', linewidth=2, alpha=0.7)
    axes[0].set_xlabel('Sample', fontsize=12)
    axes[0].set_ylabel('Normalized Workload', fontsize=12)
    axes[0].set_title('Prediction vs True Values (Full)', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # 局部预测对比（前200个样本）
    n_samples = min(200, len(y_test))
    axes[1].plot(y_test[:n_samples], label='True Values', linewidth=2, alpha=0.7, marker='o', markersize=4)
    axes[1].plot(y_pred[:n_samples], label='Predictions', linewidth=2, alpha=0.7, marker='s', markersize=4)
    axes[1].set_xlabel('Sample', fontsize=12)
    axes[1].set_ylabel('Normalized Workload', fontsize=12)
    axes[1].set_title(f'Prediction vs True Values (First {n_samples} samples)', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{config.result_save_path}/prediction_results.png', dpi=300, bbox_inches='tight')
    print(f"预测结果已保存到 {config.result_save_path}/prediction_results.png")
    plt.close()
    
    # 3. 散点图
    plt.figure(figsize=(10, 10))
    plt.scatter(y_test, y_pred, alpha=0.5, s=20)
    
    # 绘制理想预测线
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('True Values', fontsize=12)
    plt.ylabel('Predictions', fontsize=12)
    plt.title('Prediction Scatter Plot', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig(f'{config.result_save_path}/scatter_plot.png', dpi=300, bbox_inches='tight')
    print(f"散点图已保存到 {config.result_save_path}/scatter_plot.png")
    plt.close()
    
    # 4. 误差分布
    errors = y_test - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 误差时间序列
    axes[0].plot(errors, linewidth=1, alpha=0.7)
    axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Sample', fontsize=12)
    axes[0].set_ylabel('Error', fontsize=12)
    axes[0].set_title('Prediction Errors Over Time', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # 误差直方图
    axes[1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Error', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Error Distribution', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{config.result_save_path}/error_analysis.png', dpi=300, bbox_inches='tight')
    print(f"误差分析已保存到 {config.result_save_path}/error_analysis.png")
    plt.close()


# ========== 保存结果 ==========
def save_results(model, history, metrics, config):
    """
    保存模型和结果
    """
    print("\n正在保存结果...")
    os.makedirs(config.model_save_path, exist_ok=True)
    os.makedirs(config.result_save_path, exist_ok=True)
    
    # 保存最终模型
    model.save(f'{config.model_save_path}/final_model.h5')
    print(f"模型已保存到 {config.model_save_path}/final_model.h5")
    
    # 保存评估指标
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(f'{config.result_save_path}/evaluation_metrics.csv', index=False)
    print(f"评估指标已保存到 {config.result_save_path}/evaluation_metrics.csv")
    
    # 保存训练历史
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(f'{config.result_save_path}/training_history.csv', index=False)
    print(f"训练历史已保存到 {config.result_save_path}/training_history.csv")


# ========== 主函数 ==========
def main(config=None):
    """
    主训练流程 (修改版)
    """
    print("="*70)
    print(" "*10 + "VMD-CNN-Attention-BiLSTM 算力需求预测 (防泄露版)")
    print("="*70)
    
    # 配置
    if config is None:
        config = Config()
    
    if not 0 < config.test_split < 1:
        raise ValueError("test_split must be between 0 and 1")
    if not 0 < config.validation_split < 1 - config.test_split:
        raise ValueError("validation_split must leave a nonempty training fraction")

    keras.utils.set_random_seed(config.random_seed)

    # 1. 加载数据
    _, df = load_and_preprocess_data(config)
    
    # 2. VMD 分解 (防泄露策略：Split + Buffer)
    # train_imfs 对应 train_raw
    # test_imfs 对应 test_raw
    train_imfs, test_imfs, train_raw, test_raw = process_vmd_secure(df, config)
    
    # 3. 归一化 & 准备序列数据
    # X_train_full 包含了 (训练集 + 验证集)
    X_train_full, y_train_full, X_test, y_test, scaler = prepare_sequences_and_normalize(
        train_imfs, test_imfs, train_raw, test_raw, config
    )
    
    # 4. 从 X_train_full 中再次划分出 验证集 (Validation Set)
    # 注意：这里不需要 shuffle=False 的严格时间切分，因为我们已经处理好了序列
    # 但为了可视化方便，通常还是保持 shuffle=False
    val_split_ratio = config.validation_split / (1 - config.test_split) # 调整比例
    if int(np.ceil(len(X_train_full) * val_split_ratio)) >= len(X_train_full):
        raise ValueError("The validation split leaves no training windows")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=val_split_ratio,
        shuffle=False 
    )
    
    print(f"\n最终数据集形状:")
    print(f"训练集 X: {X_train.shape}, y: {y_train.shape}")
    print(f"验证集 X: {X_val.shape},   y: {y_val.shape}")
    print(f"测试集 X: {X_test.shape},  y: {y_test.shape}")
    
    # 5. 构建模型 (输入形状基于 K 个分量)
    input_shape = (X_train.shape[1], X_train.shape[2])  # (lookback, K)
    model = build_model(config, input_shape)
    
    # 6. 训练模型
    history = train_model(model, X_train, y_train, X_val, y_val, config)
    
    # 7. 评估模型
    y_pred, metrics = evaluate_model(model, X_test, y_test, config)
    
    # 8. 可视化结果 (新增：保存Scaler以便将来可能反归一化)
    visualize_results(history, y_test, y_pred, config)
    
    # 9. 保存结果
    save_results(model, history, metrics, config)
    
    # 如果需要保存 Scaler 对象，可以使用 joblib
    import joblib
    joblib.dump(scaler, f'{config.model_save_path}/scaler.pkl')
    print(f"Scaler已保存到 {config.model_save_path}/scaler.pkl")
    
    print("\n" + "="*70)
    print(" "*20 + "训练完成！")
    print("="*70)
    
    return model, history, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the workload forecaster.")
    parser.add_argument("--data", default=Config.data_path, help="Workload CSV path (default: %(default)s).")
    parser.add_argument(
        "--epochs", type=int, default=Config.epochs,
        help="Maximum number of training epochs (default: %(default)s).",
    )
    parser.add_argument("--seed", type=int, default=Config.random_seed, help="Random seed for training (default: %(default)s).")
    parser.add_argument("--model-dir", default=Config.model_save_path, help="Directory for model checkpoints and the fitted scaler (default: %(default)s).")
    parser.add_argument("--result-dir", default=Config.result_save_path, help="Directory for training figures and metrics (default: %(default)s).")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")

    config = Config()
    config.data_path = args.data
    config.epochs = args.epochs
    config.random_seed = args.seed
    config.model_save_path = args.model_dir
    config.result_save_path = args.result_dir

    # 设置matplotlib中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 执行训练
    model, history, metrics = main(config)