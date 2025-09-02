"""
全局配置文件
定义项目中的各种参数、路径和配置
"""

import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
VECTORS_DIR = RESULTS_DIR / "vectors"
RECONSTRUCTIONS_DIR = RESULTS_DIR / "reconstructions"
VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"

# 创建必要的目录
for dir_path in [DATA_DIR, RESULTS_DIR, VECTORS_DIR, RECONSTRUCTIONS_DIR, VISUALIZATIONS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# 设备配置
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") is not None else "cpu"

# 图像AutoEncoder配置
IMAGE_CONFIG = {
    "latent_dim": 128,           # 潜在空间维度
    "image_size": 28,            # 图像尺寸 (MNIST: 28x28)
    "channels": 1,               # 图像通道数
    "batch_size": 64,
    "learning_rate": 0.001,
    "epochs": 50,
    "hidden_dims": [32, 64, 128, 256]  # 编码器隐藏层维度
}

# 文本AutoEncoder配置
TEXT_CONFIG = {
    "latent_dim": 64,            # 潜在空间维度
    "vocab_size": 10000,         # 词汇表大小
    "embedding_dim": 128,        # 词嵌入维度
    "hidden_dim": 256,           # LSTM隐藏层维度
    "max_length": 200,           # 最大序列长度
    "batch_size": 32,
    "learning_rate": 0.001,
    "epochs": 30
}

# 音频AutoEncoder配置
AUDIO_CONFIG = {
    "latent_dim": 256,           # 潜在空间维度
    "sample_rate": 16000,        # 采样率
    "duration": 3.0,             # 音频片段时长(秒)
    "n_mels": 128,               # Mel频谱图频率维度
    "n_frames": 128,             # Mel频谱图时间维度
    "batch_size": 16,
    "learning_rate": 0.001,
    "epochs": 40
}

# 表格数据AutoEncoder配置
CSV_CONFIG = {
    "latent_dim": 32,            # 潜在空间维度
    "hidden_dims": [128, 64],    # 隐藏层维度
    "batch_size": 32,
    "learning_rate": 0.001,
    "epochs": 100,
    "dropout": 0.2
}

# 通用训练配置
TRAINING_CONFIG = {
    "save_interval": 10,         # 保存间隔(epoch)
    "log_interval": 100,         # 日志间隔(batch)
    "early_stopping_patience": 15,  # 早停耐心值
    "validation_split": 0.2,     # 验证集比例
    "random_seed": 42            # 随机种子
}

# 可视化配置
VISUALIZATION_CONFIG = {
    "figure_size": (12, 8),
    "dpi": 100,
    "save_format": "png",
    "color_palette": "viridis"
}

# 向量存储配置
VECTOR_STORAGE_CONFIG = {
    "format": "numpy",           # 存储格式: numpy, pickle, h5py
    "compression": True,         # 是否压缩
    "metadata": True             # 是否保存元数据
}
