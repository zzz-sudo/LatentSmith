"""
文本AutoEncoder模型
使用LSTM和注意力机制实现文本的编码和解码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np
from pathlib import Path

class TextEncoder(nn.Module):
    """文本编码器 - 将文本压缩到潜在空间"""
    
    def __init__(self,
                 vocab_size: int,
                 embedding_dim: int,
                 hidden_dim: int,
                 latent_dim: int,
                 num_layers: int = 2,
                 dropout: float = 0.2):
        """
        初始化文本编码器
        
        Args:
            vocab_size: 词汇表大小
            embedding_dim: 词嵌入维度
            hidden_dim: LSTM隐藏层维度
            latent_dim: 潜在空间维度
            num_layers: LSTM层数
            dropout: Dropout率
        """
        super(TextEncoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM编码器
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,  # 双向LSTM
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # 映射到潜在空间
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)
        
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入文本张量 (batch_size, seq_len)
            
        Returns:
            (mu, logvar): 均值和对数方差
        """
        batch_size, seq_len = x.size()
        
        # 词嵌入
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        embedded = self.dropout_layer(embedded)
        
        # LSTM编码
        lstm_out, (hidden, cell) = self.lstm(embedded)
        # lstm_out: (batch_size, seq_len, hidden_dim * 2)
        
        # 注意力机制
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        # attn_out: (batch_size, seq_len, hidden_dim * 2)
        
        # 全局平均池化
        pooled = torch.mean(attn_out, dim=1)  # (batch_size, hidden_dim * 2)
        
        # 映射到潜在空间
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        
        return mu, logvar
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码文本到潜在向量
        
        Args:
            x: 输入文本
            
        Returns:
            潜在向量
        """
        mu, _ = self.forward(x)
        return mu

class TextDecoder(nn.Module):
    """文本解码器 - 从潜在向量重建文本"""
    
    def __init__(self,
                 vocab_size: int,
                 embedding_dim: int,
                 hidden_dim: int,
                 latent_dim: int,
                 max_length: int,
                 num_layers: int = 2,
                 dropout: float = 0.2):
        """
        初始化文本解码器
        
        Args:
            vocab_size: 词汇表大小
            embedding_dim: 词嵌入维度
            hidden_dim: LSTM隐藏层维度
            latent_dim: 潜在空间维度
            max_length: 最大序列长度
            num_layers: LSTM层数
            dropout: Dropout率
        """
        super(TextDecoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.max_length = max_length
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 从潜在空间映射到初始状态
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.latent_to_cell = nn.Linear(latent_dim, hidden_dim * num_layers)
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM解码器
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dim, vocab_size)
        
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, z: torch.Tensor, target: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: 潜在向量 (batch_size, latent_dim)
            target: 目标序列（训练时使用）
            
        Returns:
            重建的文本张量
        """
        batch_size = z.size(0)
        
        # 从潜在向量初始化LSTM状态
        h0 = self.latent_to_hidden(z).view(self.num_layers, batch_size, self.hidden_dim)
        c0 = self.latent_to_cell(z).view(self.num_layers, batch_size, self.hidden_dim)
        
        if target is not None:
            # 训练模式：使用教师强制
            embedded = self.embedding(target)
            embedded = self.dropout_layer(embedded)
            
            lstm_out, _ = self.lstm(embedded, (h0, c0))
            output = self.output_layer(lstm_out)
            
            return output
        else:
            # 推理模式：自回归生成
            outputs = []
            current_input = torch.zeros(batch_size, 1, dtype=torch.long, device=z.device)
            
            for _ in range(self.max_length):
                embedded = self.embedding(current_input)
                embedded = self.dropout_layer(embedded)
                
                lstm_out, (h0, c0) = self.lstm(embedded, (h0, c0))
                output = self.output_layer(lstm_out)
                
                # 选择最可能的词
                next_word = torch.argmax(output, dim=-1)
                outputs.append(output)
                
                # 更新输入
                current_input = next_word
            
            return torch.cat(outputs, dim=1)

class TextAutoEncoder(nn.Module):
    """文本AutoEncoder完整模型"""
    
    def __init__(self,
                 vocab_size: int,
                 embedding_dim: int = 128,
                 hidden_dim: int = 256,
                 latent_dim: int = 64,
                 max_length: int = 200,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 use_vae: bool = False):
        """
        初始化文本AutoEncoder
        
        Args:
            vocab_size: 词汇表大小
            embedding_dim: 词嵌入维度
            hidden_dim: LSTM隐藏层维度
            latent_dim: 潜在空间维度
            max_length: 最大序列长度
            num_layers: LSTM层数
            dropout: Dropout率
            use_vae: 是否使用变分自编码器
        """
        super(TextAutoEncoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.max_length = max_length
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_vae = use_vae
        
        # 创建编码器和解码器
        self.encoder = TextEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.decoder = TextDecoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            max_length=max_length,
            num_layers=num_layers,
            dropout=dropout
        )
        
    def forward(self, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入文本
            target: 目标序列（训练时使用）
            
        Returns:
            (reconstructed, mu, logvar): 重建文本、均值、对数方差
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
        reconstructed = self.decoder(z, target)
        
        return reconstructed, mu, logvar
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码文本到潜在向量
        
        Args:
            x: 输入文本
            
        Returns:
            潜在向量
        """
        return self.encoder.encode(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        从潜在向量解码文本
        
        Args:
            z: 潜在向量
            
        Returns:
            重建的文本
        """
        return self.decoder(z, target=None)
    
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """
        重建文本
        
        Args:
            x: 输入文本
            
        Returns:
            重建的文本
        """
        reconstructed, _, _ = self.forward(x)
        return reconstructed
    
    def get_latent_vectors(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取潜在向量表示
        
        Args:
            x: 输入文本
            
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
            'vocab_size': self.vocab_size,
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim,
            'latent_dim': self.latent_dim,
            'max_length': self.max_length,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'use_vae': self.use_vae
        }, save_path)
        
        print(f"模型已保存到: {save_path}")
    
    @classmethod
    def load_model(cls, model_path: str, device: str = 'cpu'):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=device)
        
        model = cls(
            vocab_size=checkpoint['vocab_size'],
            embedding_dim=checkpoint['embedding_dim'],
            hidden_dim=checkpoint['hidden_dim'],
            latent_dim=checkpoint['latent_dim'],
            max_length=checkpoint['max_length'],
            num_layers=checkpoint['num_layers'],
            dropout=checkpoint['dropout'],
            use_vae=checkpoint['use_vae']
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        return model
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        info = {
            'model_type': 'TextAutoEncoder',
            'vocab_size': self.vocab_size,
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim,
            'latent_dim': self.latent_dim,
            'max_length': self.max_length,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'use_vae': self.use_vae,
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }
        return info

def create_text_autoencoder(vocab_size: int,
                           embedding_dim: int = 128,
                           hidden_dim: int = 256,
                           latent_dim: int = 64,
                           max_length: int = 200,
                           num_layers: int = 2,
                           dropout: float = 0.2,
                           use_vae: bool = False) -> TextAutoEncoder:
    """
    创建文本AutoEncoder的便捷函数
    
    Args:
        vocab_size: 词汇表大小
        embedding_dim: 词嵌入维度
        hidden_dim: LSTM隐藏层维度
        latent_dim: 潜在空间维度
        max_length: 最大序列长度
        num_layers: LSTM层数
        dropout: Dropout率
        use_vae: 是否使用变分自编码器
        
    Returns:
        TextAutoEncoder实例
    """
    return TextAutoEncoder(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        max_length=max_length,
        num_layers=num_layers,
        dropout=dropout,
        use_vae=use_vae
    )
