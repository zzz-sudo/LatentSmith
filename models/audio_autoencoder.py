"""
音频AutoEncoder模型
使用1D卷积和LSTM实现音频的编码和解码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np
from pathlib import Path

class AudioEncoder(nn.Module):
    """音频编码器 - 将音频特征压缩到潜在空间"""
    
    def __init__(self,
                 input_channels: int = 1,
                 hidden_dims: list = [32, 64, 128],
                 latent_dim: int = 256,
                 n_mels: int = 128,
                 n_frames: int = 128):
        """
        初始化音频编码器
        
        Args:
            input_channels: 输入通道数
            hidden_dims: 隐藏层维度列表
            latent_dim: 潜在空间维度
            n_mels: Mel频谱图频率维度
            n_frames: Mel频谱图时间维度
        """
        super(AudioEncoder, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.n_mels = n_mels
        self.n_frames = n_frames
        
        # 构建编码器网络
        self._build_encoder()
        
    def _build_encoder(self):
        """构建编码器网络架构"""
        layers = []
        in_channels = self.input_channels
        
        # 1D卷积层处理时间维度
        for h_dim in self.hidden_dims:
            layers.extend([
                nn.Conv1d(in_channels, h_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            in_channels = h_dim
        
        self.conv_layers = nn.Sequential(*layers)
        
        # 计算卷积后的特征维度
        self.conv_output_size = self.n_frames // (2 ** len(self.hidden_dims))
        self.conv_output_dim = self.hidden_dims[-1] * self.n_mels
        
        # LSTM层处理序列信息
        self.lstm = nn.LSTM(
            input_size=self.n_mels,
            hidden_size=self.hidden_dims[-1],
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )
        
        # 映射到潜在空间
        self.fc_mu = nn.Linear(self.hidden_dims[-1] * 2, self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dims[-1] * 2, self.latent_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入音频特征张量 (batch_size, n_mels, n_frames) 或 (batch_size, channels, n_mels, n_frames)
            
        Returns:
            (mu, logvar): 均值和对数方差
        """
        batch_size = x.size(0)
        
        # 处理输入维度
        if x.dim() == 3:
            # 输入是 (batch_size, n_mels, n_frames)，添加通道维度
            x = x.unsqueeze(1)  # 变成 (batch_size, 1, n_mels, n_frames)
        elif x.dim() == 4:
            # 输入已经是 (batch_size, channels, n_mels, n_frames)
            pass
        else:
            raise ValueError(f"Expected 3D or 4D input, got {x.dim()}D")
        
        # 重塑输入以适应1D卷积
        # 从 (batch_size, channels, n_mels, n_frames) 到 (batch_size, channels, n_frames)
        x = x.mean(dim=2)  # 在频率维度上平均
        
        # 1D卷积特征提取
        conv_out = self.conv_layers(x)  # (batch_size, hidden_dim, conv_output_size)
        
        # 重塑为LSTM输入格式
        # 从 (batch_size, hidden_dim, conv_output_size) 到 (batch_size, conv_output_size, hidden_dim)
        conv_out = conv_out.transpose(1, 2)
        
        # LSTM处理序列
        lstm_out, (hidden, cell) = self.lstm(conv_out)
        # lstm_out: (batch_size, conv_output_size, hidden_dim * 2)
        
        # 全局平均池化
        pooled = torch.mean(lstm_out, dim=1)  # (batch_size, hidden_dim * 2)
        
        # 映射到潜在空间
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        
        return mu, logvar
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码音频特征到潜在向量
        
        Args:
            x: 输入音频特征
            
        Returns:
            潜在向量
        """
        mu, _ = self.forward(x)
        return mu

class AudioDecoder(nn.Module):
    """音频解码器 - 从潜在向量重建音频特征"""
    
    def __init__(self,
                 latent_dim: int,
                 hidden_dims: list = [128, 64, 32],
                 output_channels: int = 1,
                 n_mels: int = 128,
                 n_frames: int = 128):
        """
        初始化音频解码器
        
        Args:
            latent_dim: 潜在空间维度
            hidden_dims: 隐藏层维度列表
            output_channels: 输出通道数
            n_mels: Mel频谱图频率维度
            n_frames: Mel频谱图时间维度
        """
        super(AudioDecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.output_channels = output_channels
        self.n_mels = n_mels
        self.n_frames = n_frames
        
        # 构建解码器网络
        self._build_decoder()
        
    def _build_decoder(self):
        """构建解码器网络架构"""
        # 计算初始特征图尺寸
        # 对于stride=2的转置卷积，每次尺寸翻倍
        current_size = self.n_frames
        for _ in self.hidden_dims:
            current_size = (current_size + 2 - 3) // 2 + 1  # 编码器的逆过程
        
        self.initial_size = current_size
        self.initial_dim = self.hidden_dims[0] * self.n_mels
        
        # 从潜在空间映射到初始特征
        self.fc = nn.Linear(self.latent_dim, self.initial_dim)
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=self.n_mels,
            hidden_size=self.hidden_dims[0],
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        
        # 1D转置卷积层
        layers = []
        in_channels = self.hidden_dims[0]
        
        for i, h_dim in enumerate(self.hidden_dims[1:]):
            layers.extend([
                nn.ConvTranspose1d(in_channels, h_dim, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            in_channels = h_dim
        
        # 最后一层输出
        layers.extend([
            nn.ConvTranspose1d(in_channels, self.output_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()  # 输出范围[0, 1]
        ])
        
        self.deconv_layers = nn.Sequential(*layers)
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: 潜在向量 (batch_size, latent_dim)
            
        Returns:
            重建的音频特征张量
        """
        batch_size = z.size(0)
        
        # 从潜在空间映射到特征
        x = self.fc(z)
        x = x.view(batch_size, self.hidden_dims[0], self.n_mels)
        
        # 重塑为LSTM输入格式
        x = x.transpose(1, 2)  # (batch_size, n_mels, hidden_dim)
        
        # LSTM处理
        lstm_out, _ = self.lstm(x)
        # lstm_out: (batch_size, n_mels, hidden_dim)
        
        # 重塑为转置卷积输入格式
        x = lstm_out.transpose(1, 2)  # (batch_size, hidden_dim, n_mels)
        
        # 转置卷积重建
        x = self.deconv_layers(x)
        
        # 确保输出尺寸与目标尺寸匹配
        if x.size(2) != self.n_frames:
            # 如果尺寸不匹配，进行裁剪或填充
            if x.size(2) > self.n_frames:
                x = x[:, :, :self.n_frames]
            else:
                # 填充到目标尺寸
                padding = self.n_frames - x.size(2)
                x = F.pad(x, (0, padding), mode='replicate')
        
        # 重塑为最终输出格式 (batch_size, channels, n_mels, n_frames)
        x = x.unsqueeze(2).expand(-1, -1, self.n_mels, -1)
        
        return x

class AudioAutoEncoder(nn.Module):
    """音频AutoEncoder完整模型"""
    
    def __init__(self,
                 input_channels: int = 1,
                 hidden_dims: list = [32, 64, 128],
                 latent_dim: int = 256,
                 n_mels: int = 128,
                 n_frames: int = 128,
                 use_vae: bool = False):
        """
        初始化音频AutoEncoder
        
        Args:
            input_channels: 输入通道数
            hidden_dims: 隐藏层维度列表
            latent_dim: 潜在空间维度
            n_mels: Mel频谱图频率维度
            n_frames: Mel频谱图时间维度
            use_vae: 是否使用变分自编码器
        """
        super(AudioAutoEncoder, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.n_mels = n_mels
        self.n_frames = n_frames
        self.use_vae = use_vae
        
        # 创建编码器和解码器
        self.encoder = AudioEncoder(
            input_channels=input_channels,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            n_mels=n_mels,
            n_frames=n_frames
        )
        
        self.decoder = AudioDecoder(
            latent_dim=latent_dim,
            hidden_dims=hidden_dims[::-1],  # 反转维度顺序
            output_channels=input_channels,
            n_mels=n_mels,
            n_frames=n_frames
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入音频特征
            
        Returns:
            (reconstructed, mu, logvar): 重建音频特征、均值、对数方差
        """
        # 编码
        mu, logvar = self.encoder(x)
        
        if self.use_vae:
            # 重参数化技巧
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu
        
        # 解码
        reconstructed = self.decoder(z)
        
        return reconstructed, mu, logvar
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码音频特征到潜在向量
        
        Args:
            x: 输入音频特征
            
        Returns:
            潜在向量
        """
        return self.encoder.encode(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        从潜在向量解码音频特征
        
        Args:
            z: 潜在向量
            
        Returns:
            重建的音频特征
        """
        return self.decoder(z)
    
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """
        重建音频特征
        
        Args:
            x: 输入音频特征
            
        Returns:
            重建的音频特征
        """
        reconstructed, _, _ = self.forward(x)
        return reconstructed
    
    def get_latent_vectors(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取潜在向量表示
        
        Args:
            x: 输入音频特征
            
        Returns:
            潜在向量
        """
        return self.encode(x)
    
    def save_model(self, save_path: str):
        """保存模型"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_channels': self.input_channels,
            'hidden_dims': self.hidden_dims,
            'latent_dim': self.latent_dim,
            'n_mels': self.n_mels,
            'n_frames': self.n_frames,
            'use_vae': self.use_vae
        }, save_path)
        
        print(f"模型已保存到: {save_path}")
    
    @classmethod
    def load_model(cls, model_path: str, device: str = 'cpu'):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=device)
        
        model = cls(
            input_channels=checkpoint['input_channels'],
            hidden_dims=checkpoint['hidden_dims'],
            latent_dim=checkpoint['latent_dim'],
            n_mels=checkpoint['n_mels'],
            n_frames=checkpoint['n_frames'],
            use_vae=checkpoint['use_vae']
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        return model
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        info = {
            'model_type': 'AudioAutoEncoder',
            'input_channels': self.input_channels,
            'hidden_dims': self.hidden_dims,
            'latent_dim': self.latent_dim,
            'n_mels': self.n_mels,
            'n_frames': self.n_frames,
            'use_vae': self.use_vae,
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }
        return info

def create_audio_autoencoder(input_channels: int = 1,
                           hidden_dims: list = [32, 64, 128],
                           latent_dim: int = 256,
                           n_mels: int = 128,
                           n_frames: int = 128,
                           use_vae: bool = False) -> AudioAutoEncoder:
    """
    创建音频AutoEncoder的便捷函数
    
    Args:
        input_channels: 输入通道数
        hidden_dims: 隐藏层维度列表
        latent_dim: 潜在空间维度
        n_mels: Mel频谱图频率维度
        n_frames: Mel频谱图时间维度
        use_vae: 是否使用变分自编码器
        
    Returns:
        AudioAutoEncoder实例
    """
    return AudioAutoEncoder(
        input_channels=input_channels,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        n_mels=n_mels,
        n_frames=n_frames,
        use_vae=use_vae
    )
