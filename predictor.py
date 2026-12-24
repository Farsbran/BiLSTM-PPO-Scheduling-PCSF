"""
预测模块 (Prediction Module)
负载预测模块，基于VMD-CNN-Attention-BiLSTM模型预测未来时间窗的算力负载
"""

import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from vmdpy import VMD
import os
from typing import Optional, Tuple


# ========== 自定义注意力层 ==========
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
        
        # Normalize attention scores across time steps.
        attention_weights = tf.nn.softmax(ait, axis=1)
        attention_weights = tf.expand_dims(attention_weights, -1)
        
        # Pool the time axis into one feature vector per sample.
        weighted_input = x * attention_weights
        output = tf.reduce_sum(weighted_input, axis=1)
        
        return output
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


class WorkloadPredictor:
    """
    算力负载预测器
    
    使用已训练的VMD-CNN-Attention-BiLSTM模型进行t+1时间窗负载预测
    """
    
    def __init__(
        self,
        model_path: str = 'models/best_model.h5',
        scaler_path: str = 'models/scaler.pkl',
        vmd_alpha: int = 2000,
        vmd_tau: int = 0,
        vmd_K: int = 5,
        vmd_DC: int = 0,
        vmd_init: int = 1,
        vmd_tol: float = 1e-7,
        lookback: int = 20,
        vmd_buffer_size: int = 500,
        use_vmd: bool = True
    ):
        """
        初始化预测器
        
        Args:
            model_path: 预训练模型路径
            scaler_path: 与预训练模型对应的归一化器路径
            vmd_alpha: VMD惩罚因子
            vmd_tau: VMD噪声容忍度
            vmd_K: VMD分解模态数
            vmd_DC: VMD是否强制DC部分
            vmd_init: VMD初始化方式
            vmd_tol: VMD收敛容忍度
            lookback: 历史窗口大小
            vmd_buffer_size: VMD缓冲区大小
            use_vmd: 是否使用VMD分解（消融实验用）
        """
        if lookback < 1:
            raise ValueError("lookback must be positive")
        if vmd_buffer_size < 0:
            raise ValueError("vmd_buffer_size must be non-negative")
        if use_vmd and lookback + vmd_buffer_size < 2:
            raise ValueError("VMD requires at least two history samples")

        self.model_path = model_path
        self.scaler_path = scaler_path
        
        # VMD参数
        self.vmd_alpha = vmd_alpha
        self.vmd_tau = vmd_tau
        self.vmd_K = vmd_K
        self.vmd_DC = vmd_DC
        self.vmd_init = vmd_init
        self.vmd_tol = vmd_tol
        self.use_vmd = use_vmd
        
        # 时间窗口参数
        self.lookback = lookback
        self.vmd_buffer_size = vmd_buffer_size
        
        # 模型和归一化器
        self.model: Optional[keras.Model] = None
        self.scaler: Optional[object] = None
        
        # 历史数据缓冲区
        self.history_buffer = []  # 原始历史数据
        self.imf_buffer = None    # IMF缓冲区
        
        # 加载模型和归一化器
        self._load_model()
        self._load_scaler()
        
        print(f"[OK] WorkloadPredictor initialized successfully")
        print(f"   - Model: {model_path}")
        print(f"   - Scaler: {scaler_path}")
        print(f"   - VMD: {'ON' if use_vmd else 'OFF'}, Lookback={lookback}")
    
    def _load_model(self):
        """加载预训练模型"""
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # 加载模型（使用本地定义的AttentionLayer）
        # 使用 compile=False 避免 Keras 版本兼容性问题
        self.model = keras.models.load_model(
            self.model_path,
            custom_objects={'AttentionLayer': AttentionLayer},
            compile=False  # 只加载架构和权重，不加载训练配置
        )
        print(f"[OK] Model loaded from {self.model_path}")
    
    def _load_scaler(self):
        """加载归一化器"""
        if not os.path.isfile(self.scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {self.scaler_path}")
        
        self.scaler = joblib.load(self.scaler_path)
        print(f"[OK] Scaler loaded from {self.scaler_path}")
    
    def _perform_vmd(self, data: np.ndarray) -> np.ndarray:
        """
        执行VMD分解
        
        Args:
            data: 输入时间序列数据
            
        Returns:
            IMFs: (K, N) 分解后的模态分量
        """
        sample_count = len(data)
        # vmdpy discards the last sample of an odd-length series.
        signal = np.pad(data, (0, sample_count % 2), mode="edge")
        u, _, _ = VMD(
            signal,
            self.vmd_alpha,
            self.vmd_tau,
            self.vmd_K,
            self.vmd_DC,
            self.vmd_init,
            self.vmd_tol
        )
        # Remove the padded step so each mode matches the original series length.
        return u[:, :sample_count]
    
    def _required_history(self) -> int:
        """Count lookback samples and any additional VMD buffer samples."""
        return self.lookback + (self.vmd_buffer_size if self.use_vmd else 0)

    def update_history(self, new_workload: float, trim: bool = True):
        """
        更新历史缓冲区
        
        Args:
            new_workload: 新的负载值
            trim: 是否只保留预测所需的最新样本（初始加载时可设为 False）
        """
        if not np.isfinite(new_workload):
            raise ValueError("Workload history requires a finite numeric value")
        self.history_buffer.append(new_workload)
        
        # 维持缓冲区大小（仅在trim=True时）
        if trim:
            del self.history_buffer[:-self._required_history()]
    
    def predict_next_workload(self, current_workload: Optional[float] = None) -> float:
        """
        预测下一个时间窗的负载。历史样本数不足时抛出 ValueError。
        
        Args:
            current_workload: 当前时间窗的负载（可选，用于更新历史）
            
        Returns:
            predicted_workload: 预测的下一时间窗负载值
        """
        # 如果提供了当前负载，更新历史
        if current_workload is not None:
            self.update_history(current_workload)
        
        # 检查历史数据是否足够
        min_required = self._required_history()
        if len(self.history_buffer) < min_required:
            raise ValueError(
                f"Insufficient history data. Required: {min_required}, "
                f"Got: {len(self.history_buffer)}"
            )
        
        history_array = np.array(self.history_buffer)
        
        if self.use_vmd:
            # 完整路径: VMD分解 → 归一化 → 模型预测
            imfs = self._perform_vmd(history_array)  # Shape: (K, N)
            imfs_T = imfs.T  # (N, K)
            imfs_scaled = self.scaler.transform(imfs_T)
            X_input = imfs_scaled[-self.lookback:, :]  # (lookback, K)
        else:
            # 消融路径: 直接使用原始序列 → 归一化 → 模型预测
            raw_scaled = self.scaler.transform(history_array.reshape(-1, 1)).flatten()
            X_input = raw_scaled[-self.lookback:]  # (lookback,)
            # w/o VMD 模型输入形状为 (lookback, 1)
            X_input = X_input.reshape(-1, 1)  # (lookback, 1)
        
        X_input = np.expand_dims(X_input, axis=0)   # (1, lookback, features)
        
        # 模型预测
        prediction = np.asarray(self.model.predict(X_input, verbose=0))
        if prediction.shape not in ((1,), (1, 1)):
            raise ValueError(f"Expected one forecast value, got shape {prediction.shape}")
        value = float(prediction.item())
        if not np.isfinite(value):
            raise ValueError("Forecast output must be finite")
        return value
    
    def reset(self):
        """清空历史负载和 IMF 缓冲区。"""
        self.history_buffer = []
        self.imf_buffer = None
        print("[OK] Predictor reset")
    
    def get_buffer_status(self) -> dict:
        """
        获取缓冲区状态，包括历史样本数及是否达到预测所需的样本数。
        
        Returns:
            status: 缓冲区状态字典
        """
        min_required = self._required_history()
        return {
            'buffer_size': len(self.history_buffer),
            'required_for_prediction': min_required,
            'ready_for_prediction': len(self.history_buffer) >= min_required
        }


if __name__ == "__main__":
    """测试预测器"""
    print("="*70)
    print("Testing WorkloadPredictor")
    print("="*70)
    
    # 初始化预测器
    predictor = WorkloadPredictor()
    
    # 检查状态
    status = predictor.get_buffer_status()
    print(f"\n初始状态: {status}")
    
    # 模拟加载历史数据
    print("\n模拟加载历史数据...")
    import pandas as pd
    
    df = pd.read_csv('workload_aggregated_60s.csv')
    # 加载550个历史点（超过所需的520个）
    historical_data = df['normalized_workload'].values[:550]
    
    for workload in historical_data:
        predictor.update_history(workload, trim=False)  # 初始加载时不修剪
    
    status = predictor.get_buffer_status()
    print(f"加载后状态: {status}")
    
    # 进行预测
    if status['ready_for_prediction']:
        print("\n开始预测...")
        try:
            predicted = predictor.predict_next_workload()
            print(f"✅ 预测成功!")
            print(f"   预测负载: {predicted:.6f}")
        except Exception as e:
            print(f"❌ 预测失败: {e}")
    else:
        print("⚠️  数据不足，无法预测")
    
    print("\n" + "="*70)
