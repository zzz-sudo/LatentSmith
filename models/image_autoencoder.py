"""
图像AutoEncoder模型
使用卷积神经网络实现图像的编码和解码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np
from pathlib import Path
import json

class ImageEncoder(nn.Module):
    """图像编码器 - 将图像压缩到潜在空间"""
    
    def __init__(self, 
                 input_channels: int = 1,
                 hidden_dims: list = [32, 64, 128, 256],
                 latent_dim: int = 128,
                 image_size: int = 28):
        """
        初始化图像编码器
        
        Args:
            input_channels: 输入通道数
            hidden_dims: 隐藏层维度列表
            latent_dim: 潜在空间维度
            image_size: 图像尺寸
        """
        super(ImageEncoder, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # 构建编码器网络
        self._build_encoder()
        
    def _build_encoder(self):
        """构建编码器网络架构"""
        layers = []
        in_channels = self.input_channels
        
        # 卷积层
        for h_dim in self.hidden_dims:
            layers.extend([
                nn.Conv2d(in_channels, h_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(h_dim),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            in_channels = h_dim
        
        self.conv_layers = nn.Sequential(*layers)
        
        # 计算卷积后的特征图尺寸
        # 对于stride=2的卷积，每次尺寸减半
        # 但是需要考虑padding=1的影响
        current_size = self.image_size
        for _ in self.hidden_dims:
            current_size = (current_size + 2 - 3) // 2 + 1  # (size + 2*padding - kernel_size) // stride + 1
        
        self.feature_size = current_size
        self.feature_dim = self.hidden_dims[-1] * self.feature_size * self.feature_size
        
        # 全连接层映射到潜在空间
        self.fc_mu = nn.Linear(self.feature_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.feature_dim, self.latent_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像张量 (batch_size, channels, height, width)
            
        Returns:
            (mu, logvar): 均值和对数方差
        """
        # 卷积特征提取
        x = self.conv_layers(x)
        
        # 展平特征
        x = x.view(x.size(0), -1)
        
        # 映射到潜在空间
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码图像到潜在向量
        
        Args:
            x: 输入图像
            
        Returns:
            潜在向量
        """
        mu, _ = self.forward(x)
        return mu

class ImageDecoder(nn.Module):
    """图像解码器 - 从潜在向量重建图像"""
    
    def __init__(self,
                 latent_dim: int = 128,
                 hidden_dims: list = [256, 128, 64, 32],
                 output_channels: int = 1,
                 image_size: int = 28):
        """
        初始化图像解码器
        
        Args:
            latent_dim: 潜在空间维度
            hidden_dims: 隐藏层维度列表
            output_channels: 输出通道数
            image_size: 图像尺寸
        """
        super(ImageDecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.output_channels = output_channels
        self.image_size = image_size
        
        # 构建解码器网络
        self._build_decoder()
        
    def _build_decoder(self):
        """构建解码器网络架构"""
        # 计算初始特征图尺寸
        # 对于stride=2的转置卷积，每次尺寸翻倍
        # 但是需要考虑padding=1和output_padding=1的影响
        current_size = self.image_size
        for _ in self.hidden_dims:
            current_size = (current_size + 2 - 3) // 2 + 1  # 编码器的逆过程
        
        self.initial_size = current_size
        self.initial_dim = self.hidden_dims[0] * self.initial_size * self.initial_size
        
        # 从潜在空间映射到初始特征
        self.fc = nn.Linear(self.latent_dim, self.initial_dim)
        
        # 转置卷积层
        layers = []
        in_channels = self.hidden_dims[0]
        
        for i, h_dim in enumerate(self.hidden_dims[1:]):
            # 计算output_padding以确保正确的输出尺寸
            output_padding = 1 if i < len(self.hidden_dims) - 2 else 0
            layers.extend([
                nn.ConvTranspose2d(in_channels, h_dim, kernel_size=3, stride=2, padding=1, output_padding=output_padding),
                nn.BatchNorm2d(h_dim),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            in_channels = h_dim
        
        # 最后一层输出
        layers.extend([
            nn.ConvTranspose2d(in_channels, self.output_channels, kernel_size=3, stride=2, padding=1, output_padding=0),
            nn.Sigmoid()  # 输出范围[0, 1]
        ])
        
        # 添加裁剪层确保输出尺寸与输入尺寸一致
        self.crop_size = self.image_size
        
        self.deconv_layers = nn.Sequential(*layers)
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: 潜在向量 (batch_size, latent_dim)
            
        Returns:
            重建的图像张量
        """
        # 从潜在空间映射到特征
        x = self.fc(z)
        x = x.view(x.size(0), self.hidden_dims[0], self.initial_size, self.initial_size)
        
        # 转置卷积重建图像
        x = self.deconv_layers(x)
        
        # 裁剪到目标尺寸
        if x.size(2) != self.crop_size or x.size(3) != self.crop_size:
            x = x[:, :, :self.crop_size, :self.crop_size]
        
        return x

class ImageAutoEncoder(nn.Module):
    """图像AutoEncoder完整模型"""
    
    def __init__(self,
                 input_channels: int = 1,
                 hidden_dims: list = [32, 64, 128, 256],
                 latent_dim: int = 128,
                 image_size: int = 28,
                 use_vae: bool = False):
        """
        初始化图像AutoEncoder
        
        Args:
            input_channels: 输入通道数
            hidden_dims: 隐藏层维度列表
            latent_dim: 潜在空间维度
            image_size: 图像尺寸
            use_vae: 是否使用变分自编码器
        """
        super(ImageAutoEncoder, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.use_vae = use_vae
        
        # 创建编码器和解码器
        self.encoder = ImageEncoder(
            input_channels=input_channels,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            image_size=image_size
        )
        
        self.decoder = ImageDecoder(
            latent_dim=latent_dim,
            hidden_dims=hidden_dims[::-1],  # 反转维度顺序
            output_channels=input_channels,
            image_size=image_size
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像
            
        Returns:
            (reconstructed, mu, logvar): 重建图像、均值、对数方差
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
        编码图像到潜在向量
        
        Args:
            x: 输入图像
            
        Returns:
            潜在向量
        """
        return self.encoder.encode(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        从潜在向量解码图像
        
        Args:
            z: 潜在向量
            
        Returns:
            重建的图像
        """
        return self.decoder(z)
    
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """
        重建图像
        
        Args:
            x: 输入图像
            
        Returns:
            重建的图像
        """
        reconstructed, _, _ = self.forward(x)
        return reconstructed
    
    def get_latent_vectors(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取潜在向量表示
        
        Args:
            x: 输入图像
            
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
            'image_size': self.image_size,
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
            image_size=checkpoint['image_size'],
            use_vae=checkpoint['use_vae']
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        return model
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        info = {
            'model_type': 'ImageAutoEncoder',
            'input_channels': self.input_channels,
            'hidden_dims': self.hidden_dims,
            'latent_dim': self.latent_dim,
            'image_size': self.image_size,
            'use_vae': self.use_vae,
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }
        return info

def create_image_autoencoder(input_channels: int = 1,
                           hidden_dims: list = [32, 64, 128, 256],
                           latent_dim: int = 128,
                           image_size: int = 28,
                           use_vae: bool = False) -> ImageAutoEncoder:
    """
    创建图像AutoEncoder的便捷函数
    
    Args:
        input_channels: 输入通道数
        hidden_dims: 隐藏层维度列表
        latent_dim: 潜在空间维度
        image_size: 图像尺寸
        use_vae: 是否使用变分自编码器
        
    Returns:
        ImageAutoEncoder实例
    """
    return ImageAutoEncoder(
        input_channels=input_channels,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        image_size=image_size,
        use_vae=use_vae
    )
