"""
CSV AutoEncoder模型
使用全连接神经网络实现表格数据的编码和解码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np
from pathlib import Path

class CSVEncoder(nn.Module):
    """CSV数据编码器 - 将表格特征压缩到潜在空间"""
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: list = [128, 64],
                 latent_dim: int = 32,
                 dropout: float = 0.2):
        """
        初始化CSV编码器
        
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            latent_dim: 潜在空间维度
            dropout: Dropout率
        """
        super(CSVEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.dropout = dropout
        
        # 构建编码器网络
        self._build_encoder()
        
    def _build_encoder(self):
        """构建编码器网络架构"""
        layers = []
        in_dim = self.input_dim
        
        # 隐藏层
        for h_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(self.dropout)
            ])
            in_dim = h_dim
        
        self.hidden_layers = nn.Sequential(*layers)
        
        # 映射到潜在空间
        self.fc_mu = nn.Linear(in_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(in_dim, self.latent_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入特征张量 (batch_size, input_dim)
            
        Returns:
            (mu, logvar): 均值和对数方差
        """
        # 隐藏层特征提取
        hidden = self.hidden_layers(x)
        
        # 映射到潜在空间
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        
        return mu, logvar
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码特征到潜在向量
        
        Args:
            x: 输入特征
            
        Returns:
            潜在向量
        """
        mu, _ = self.forward(x)
        return mu

class CSVDecoder(nn.Module):
    """CSV数据解码器 - 从潜在向量重建表格特征"""
    
    def __init__(self,
                 latent_dim: int,
                 hidden_dims: list = [64, 128],
                 output_dim: int = 13,
                 dropout: float = 0.2):
        """
        初始化CSV解码器
        
        Args:
            latent_dim: 潜在空间维度
            hidden_dims: 隐藏层维度列表
            output_dim: 输出特征维度
            dropout: Dropout率
        """
        super(CSVDecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout = dropout
        
        # 构建解码器网络
        self._build_decoder()
        
    def _build_decoder(self):
        """构建解码器网络架构"""
        layers = []
        in_dim = self.latent_dim
        
        # 隐藏层
        for h_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(self.dropout)
            ])
            in_dim = h_dim
        
        self.hidden_layers = nn.Sequential(*layers)
        
        # 输出层
        self.output_layer = nn.Linear(in_dim, self.output_dim)
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: 潜在向量 (batch_size, latent_dim)
            
        Returns:
            重建的特征张量
        """
        # 隐藏层特征重建
        hidden = self.hidden_layers(z)
        
        # 输出层
        output = self.output_layer(hidden)
        
        return output

class CSVAutoEncoder(nn.Module):
    """CSV AutoEncoder完整模型"""
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: list = [128, 64],
                 latent_dim: int = 32,
                 dropout: float = 0.2,
                 use_vae: bool = False):
        """
        初始化CSV AutoEncoder
        
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            latent_dim: 潜在空间维度
            dropout: Dropout率
            use_vae: 是否使用变分自编码器
        """
        super(CSVAutoEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.use_vae = use_vae
        
        # 创建编码器和解码器
        self.encoder = CSVEncoder(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout
        )
        
        self.decoder = CSVDecoder(
            latent_dim=latent_dim,
            hidden_dims=hidden_dims[::-1],  # 反转维度顺序
            output_dim=input_dim,
            dropout=dropout
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入特征
            
        Returns:
            (reconstructed, mu, logvar): 重建特征、均值、对数方差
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
        编码特征到潜在向量
        
        Args:
            x: 输入特征
            
        Returns:
            潜在向量
        """
        return self.encoder.encode(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        从潜在向量解码特征
        
        Args:
            z: 潜在向量
            
        Returns:
            重建的特征
        """
        return self.decoder(z)
    
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """
        重建特征
        
        Args:
            x: 输入特征
            
        Returns:
            重建的特征
        """
        reconstructed, _, _ = self.forward(x)
        return reconstructed
    
    def get_latent_vectors(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取潜在向量表示
        
        Args:
            x: 输入特征
            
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
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'latent_dim': self.latent_dim,
            'dropout': self.dropout,
            'use_vae': self.use_vae
        }, save_path)
        
        print(f"模型已保存到: {save_path}")
    
    @classmethod
    def load_model(cls, model_path: str, device: str = 'cpu'):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=device)
        
        model = cls(
            input_dim=checkpoint['input_dim'],
            hidden_dims=checkpoint['hidden_dims'],
            latent_dim=checkpoint['latent_dim'],
            dropout=checkpoint['dropout'],
            use_vae=checkpoint['use_vae']
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        return model
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        info = {
            'model_type': 'CSVAutoEncoder',
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'latent_dim': self.latent_dim,
            'dropout': self.dropout,
            'use_vae': self.use_vae,
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }
        return info

def create_csv_autoencoder(input_dim: int,
                          hidden_dims: list = [128, 64],
                          latent_dim: int = 32,
                          dropout: float = 0.2,
                          use_vae: bool = False) -> CSVAutoEncoder:
    """
    创建CSV AutoEncoder的便捷函数
    
    Args:
        input_dim: 输入特征维度
        hidden_dims: 隐藏层维度列表
        latent_dim: 潜在空间维度
        dropout: Dropout率
        use_vae: 是否使用变分自编码器
        
    Returns:
        CSVAutoEncoder实例
    """
    return CSVAutoEncoder(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        dropout=dropout,
        use_vae=use_vae
    )
