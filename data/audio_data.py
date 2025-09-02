"""
音频数据加载模块
使用简化的音频数据进行音频AutoEncoder训练
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, List
import librosa
import soundfile as sf
import os

class AudioDataset(Dataset):
    """音频数据集类"""
    
    def __init__(self, audio_features: np.ndarray, labels: np.ndarray):
        """
        初始化音频数据集
        
        Args:
            audio_features: 音频特征数组
            labels: 标签数组
        """
        self.audio_features = torch.FloatTensor(audio_features)
        self.labels = torch.FloatTensor(labels)
        
    def __len__(self):
        return len(self.audio_features)
    
    def __getitem__(self, idx):
        return self.audio_features[idx], self.labels[idx]

class AudioDataLoader:
    """音频数据加载器类"""
    
    def __init__(self, 
                 data_dir: str = "./data",
                 batch_size: int = 16,
                 sample_rate: int = 16000,
                 duration: float = 3.0,
                 n_mels: int = 128,
                 n_frames: int = 128,
                 download: bool = True):
        """
        初始化音频数据加载器
        
        Args:
            data_dir: 数据存储目录
            batch_size: 批次大小
            sample_rate: 采样率
            duration: 音频片段时长(秒)
            n_mels: Mel频谱图频率维度
            n_frames: Mel频谱图时间维度
            download: 是否下载数据
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mels = n_mels
        self.n_frames = n_frames
        self.download = download
        
        # 创建数据目录
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载数据集
        self._load_datasets()
        
    def _load_datasets(self):
        """加载音频数据集"""
        print("正在加载音频数据集...")
        
        # 这里使用简化的音频数据生成
        # 在实际应用中，可以使用真实的音频数据集
        self._create_sample_data()
        
        print(f"训练集大小: {len(self.train_dataset)}")
        print(f"验证集大小: {len(self.val_dataset)}")
        print(f"测试集大小: {len(self.test_dataset)}")
        print(f"音频特征形状: {self.n_mels}x{self.n_frames}")
    
    def _create_sample_data(self):
        """创建示例音频数据（实际应用中替换为真实数据加载）"""
        # 生成不同频率的正弦波作为示例音频
        n_samples = 1000
        sample_length = int(self.sample_rate * self.duration)
        
        audio_features = []
        labels = []
        
        # 生成不同频率的音频
        frequencies = [220, 440, 880, 1760]  # A3, A4, A5, A6
        labels_map = {220: 0, 440: 1, 880: 2, 1760: 3}
        
        for freq in frequencies:
            for _ in range(n_samples // len(frequencies)):
                # 生成正弦波
                t = np.linspace(0, self.duration, sample_length)
                audio = np.sin(2 * np.pi * freq * t)
                
                # 添加噪声
                noise = np.random.normal(0, 0.1, sample_length)
                audio = audio + noise
                
                # 转换为Mel频谱图
                mel_spec = librosa.feature.melspectrogram(
                    y=audio, 
                    sr=self.sample_rate,
                    n_mels=self.n_mels,
                    n_fft=2048,
                    hop_length=512
                )
                
                # 转换为分贝单位
                mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                
                # 调整大小到固定维度
                if mel_spec_db.shape[1] > self.n_frames:
                    mel_spec_db = mel_spec_db[:, :self.n_frames]
                else:
                    # 填充到固定长度
                    padding = self.n_frames - mel_spec_db.shape[1]
                    mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, padding)), mode='constant')
                
                # 归一化到[0, 1]
                mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
                
                audio_features.append(mel_spec_db)
                labels.append(labels_map[freq])
        
        # 转换为numpy数组
        audio_features = np.array(audio_features)
        labels = np.array(labels)
        
        # 随机打乱
        indices = np.random.permutation(len(audio_features))
        audio_features = audio_features[indices]
        labels = labels[indices]
        
        # 划分数据集
        train_size = int(0.7 * len(audio_features))
        val_size = int(0.15 * len(audio_features))
        test_size = len(audio_features) - train_size - val_size
        
        train_features = audio_features[:train_size]
        train_labels = labels[:train_size]
        
        val_features = audio_features[train_size:train_size + val_size]
        val_labels = labels[train_size:train_size + val_size]
        
        test_features = audio_features[train_size + val_size:]
        test_labels = labels[train_size + val_size:]
        
        # 创建数据集对象
        self.train_dataset = AudioDataset(train_features, train_labels)
        self.val_dataset = AudioDataset(val_features, val_labels)
        self.test_dataset = AudioDataset(test_features, test_labels)
        
        # 保存音频信息
        self.frequencies = frequencies
        self.n_classes = len(frequencies)
    
    def get_data_loaders(self, 
                         train_batch_size: Optional[int] = None,
                         val_batch_size: Optional[int] = None,
                         test_batch_size: Optional[int] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        获取数据加载器
        
        Args:
            train_batch_size: 训练批次大小
            val_batch_size: 验证批次大小
            test_batch_size: 测试批次大小
            
        Returns:
            (训练加载器, 验证加载器, 测试加载器)
        """
        train_batch_size = train_batch_size or self.batch_size
        val_batch_size = val_batch_size or self.batch_size
        test_batch_size = test_batch_size or self.batch_size
        
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        return train_loader, val_loader, test_loader
    
    def get_sample_batch(self, batch_size: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取样本批次用于可视化
        
        Args:
            batch_size: 批次大小
            
        Returns:
            (样本张量, 标签张量)
        """
        sample_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        return next(iter(sample_loader))
    
    def get_data_info(self) -> dict:
        """获取数据集信息"""
        info = {
            'dataset_name': 'Audio (Synthetic)',
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset),
            'test_size': len(self.test_dataset),
            'sample_rate': self.sample_rate,
            'duration': self.duration,
            'n_mels': self.n_mels,
            'n_frames': self.n_frames,
            'n_classes': self.n_classes,
            'frequencies': self.frequencies,
            'data_dir': str(self.data_dir)
        }
        return info
    
    def get_class_distribution(self) -> dict:
        """获取类别分布"""
        class_counts = {}
        for label in self.train_dataset.labels:
            label_val = label.item()
            class_counts[label_val] = class_counts.get(label_val, 0) + 1
        
        return class_counts
    
    def plot_class_distribution(self, save_path: Optional[str] = None):
        """绘制类别分布图"""
        class_counts = self.get_class_distribution()
        
        plt.figure(figsize=(10, 6))
        classes = [f'{self.frequencies[i]}Hz' for i in sorted(class_counts.keys())]
        counts = [class_counts[i] for i in sorted(class_counts.keys())]
        
        bars = plt.bar(classes, counts, color=['red', 'orange', 'yellow', 'green'], alpha=0.7, edgecolor='black')
        plt.xlabel('音频频率', fontsize=12)
        plt.ylabel('样本数量', fontsize=12)
        plt.title('音频数据集类别分布', fontsize=16, fontweight='bold')
        
        # 在柱状图上添加数值标签
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def visualize_audio_samples(self, num_samples: int = 4, save_path: Optional[str] = None):
        """可视化音频样本"""
        sample_batch, sample_labels = self.get_sample_batch(num_samples)
        
        fig, axes = plt.subplots(2, num_samples, figsize=(3*num_samples, 6))
        
        for i in range(num_samples):
            # 获取Mel频谱图
            mel_spec = sample_batch[i].numpy()
            label = sample_labels[i].item()
            frequency = self.frequencies[label]
            
            # 显示Mel频谱图
            im = axes[0, i].imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis')
            axes[0, i].set_title(f'{frequency}Hz\nMel频谱图', fontsize=10)
            axes[0, i].set_xlabel('时间帧')
            axes[0, i].set_ylabel('Mel频率')
            
            # 显示频率分布
            freq_profile = np.mean(mel_spec, axis=1)
            axes[1, i].plot(freq_profile, range(len(freq_profile)))
            axes[1, i].set_title(f'{frequency}Hz\n频率分布', fontsize=10)
            axes[1, i].set_xlabel('强度')
            axes[1, i].set_ylabel('Mel频率')
            axes[1, i].grid(True, alpha=0.3)
        
        plt.suptitle('音频样本可视化', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_audio_from_mel(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        从Mel频谱图重建音频（简化版本）
        
        Args:
            mel_spec: Mel频谱图
            
        Returns:
            重建的音频信号
        """
        # 转换回功率谱
        mel_power = librosa.db_to_power(mel_spec)
        
        # 使用Griffin-Lim算法重建音频
        audio = librosa.feature.inverse.mel_to_audio(
            mel_power,
            sr=self.sample_rate,
            n_fft=2048,
            hop_length=512,
            n_iter=32
        )
        
        return audio

def create_audio_data_loader(data_dir: str = "./data",
                           batch_size: int = 16,
                           sample_rate: int = 16000,
                           duration: float = 3.0,
                           n_mels: int = 128,
                           n_frames: int = 128) -> AudioDataLoader:
    """
    创建音频数据加载器的便捷函数
    
    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        sample_rate: 采样率
        duration: 音频片段时长
        n_mels: Mel频谱图频率维度
        n_frames: Mel频谱图时间维度
        
    Returns:
        AudioDataLoader实例
    """
    return AudioDataLoader(
        data_dir=data_dir,
        batch_size=batch_size,
        sample_rate=sample_rate,
        duration=duration,
        n_mels=n_mels,
        n_frames=n_frames
    )
