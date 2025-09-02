"""
训练器模块
用于训练各种类型的AutoEncoder模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple, Any
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.visualization import plot_training_curves, plot_reconstructions
from utils.metrics import calculate_reconstruction_loss, generate_evaluation_report
from utils.vector_storage import save_vectors

class AutoEncoderTrainer:
    """AutoEncoder训练器基类"""
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: str = 'cuda',
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-5):
        """
        初始化训练器
        
        Args:
            model: 要训练的模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            device: 训练设备
            learning_rate: 学习率
            weight_decay: 权重衰减
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # 优化器和损失函数
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.criterion = nn.MSELoss()
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        
        # 创建结果目录
        self.results_dir = Path("./results")
        self.results_dir.mkdir(exist_ok=True)
        
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (data, _) in enumerate(self.train_loader):
            data = data.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            
            if hasattr(self.model, 'use_vae') and self.model.use_vae:
                # VAE模型
                reconstructed, mu, logvar = self.model(data)
                reconstruction_loss = self.criterion(reconstructed, data)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = reconstruction_loss + 0.1 * kl_loss
            else:
                # 标准AutoEncoder
                reconstructed = self.model.reconstruct(data)
                loss = self.criterion(reconstructed, data)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def validate_epoch(self) -> float:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for data, _ in self.val_loader:
                data = data.to(self.device)
                
                if hasattr(self.model, 'use_vae') and self.model.use_vae:
                    reconstructed, mu, logvar = self.model(data)
                    reconstruction_loss = self.criterion(reconstructed, data)
                    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = reconstruction_loss + 0.1 * kl_loss
                else:
                    reconstructed = self.model.reconstruct(data)
                    loss = self.criterion(reconstructed, data)
                
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self, 
              epochs: int = 100,
              save_interval: int = 10,
              early_stopping_patience: int = 15) -> Dict[str, List[float]]:
        """
        训练模型
        
        Args:
            epochs: 训练轮数
            save_interval: 保存间隔
            early_stopping_patience: 早停耐心值
            
        Returns:
            训练历史字典
        """
        print(f"开始训练，共{epochs}个epoch...")
        print(f"设备: {self.device}")
        print(f"训练集大小: {len(self.train_loader.dataset)}")
        print(f"验证集大小: {len(self.val_loader.dataset)}")
        
        best_model_state = None
        patience_counter = 0
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # 训练
            train_loss = self.train_epoch()
            
            # 验证
            val_loss = self.validate_epoch()
            
            # 记录损失
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # 计算训练时间
            epoch_time = time.time() - start_time
            
            # 打印进度
            print(f"Epoch [{epoch+1}/{epochs}] - "
                  f"训练损失: {train_loss:.6f}, "
                  f"验证损失: {val_loss:.6f}, "
                  f"时间: {epoch_time:.2f}s")
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # 定期保存模型
            if (epoch + 1) % save_interval == 0:
                self.save_checkpoint(epoch + 1, val_loss)
            
            # 早停检查
            if patience_counter >= early_stopping_patience:
                print(f"早停触发，在epoch {epoch+1}停止训练")
                break
        
        # 恢复最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            print(f"已恢复最佳模型，验证损失: {self.best_val_loss:.6f}")
        
        # 保存最终模型
        self.save_final_model()
        
        # 绘制训练曲线
        self.plot_training_curves()
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }
    
    def save_checkpoint(self, epoch: int, val_loss: float):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'val_loss': val_loss
        }
        
        checkpoint_path = self.results_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        print(f"检查点已保存: {checkpoint_path}")
    
    def save_final_model(self):
        """保存最终模型"""
        model_path = self.results_dir / "final_model.pth"
        
        if hasattr(self.model, 'save_model'):
            self.model.save_model(str(model_path))
        else:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss
            }, model_path)
        
        print(f"最终模型已保存: {model_path}")
    
    def plot_training_curves(self, save_path: Optional[str] = None):
        """绘制训练曲线"""
        if save_path is None:
            save_path = self.results_dir / "training_curves.png"
        
        plot_training_curves(
            self.train_losses,
            self.val_losses,
            save_path=str(save_path),
            title="AutoEncoder训练曲线"
        )
    
    def evaluate_model(self, test_loader: DataLoader) -> Dict[str, Any]:
        """评估模型性能"""
        self.model.eval()
        
        all_reconstructed = []
        all_original = []
        all_latent_vectors = []
        
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(self.device)
                
                # 获取重建结果
                if hasattr(self.model, 'use_vae') and self.model.use_vae:
                    reconstructed, mu, logvar = self.model(data)
                    latent_vectors = mu
                else:
                    reconstructed = self.model.reconstruct(data)
                    latent_vectors = self.model.get_latent_vectors(data)
                
                # 对于文本数据，将词汇概率转换为重建的序列
                if len(reconstructed.shape) == 3:  # (batch_size, seq_len, vocab_size)
                    # 取最可能的词汇索引
                    reconstructed_indices = torch.argmax(reconstructed, dim=-1)
                    all_reconstructed.append(reconstructed_indices.cpu())
                else:
                    all_reconstructed.append(reconstructed.cpu())
                
                all_original.append(data.cpu())
                all_latent_vectors.append(latent_vectors.cpu())
        
        # 合并所有批次
        all_reconstructed = torch.cat(all_reconstructed, dim=0)
        all_original = torch.cat(all_original, dim=0)
        all_latent_vectors = torch.cat(all_latent_vectors, dim=0)
        
        # 生成评估报告
        evaluation_report = generate_evaluation_report(
            all_original, all_reconstructed, all_latent_vectors
        )
        
        # 保存潜在向量
        vectors_path = self.results_dir / "latent_vectors.npy"
        save_vectors(all_latent_vectors, str(vectors_path))
        
        # 可视化重建结果
        self.visualize_reconstructions(all_original, all_reconstructed)
        
        return evaluation_report
    
    def visualize_reconstructions(self, 
                                original: torch.Tensor,
                                reconstructed: torch.Tensor,
                                num_samples: int = 8):
        """可视化重建结果"""
        save_path = self.results_dir / "reconstructions.png"
        
        plot_reconstructions(
            original, reconstructed, num_samples, str(save_path),
            title="原始数据 vs 重建数据"
        )
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"检查点已加载: {checkpoint_path}")
        print(f"当前epoch: {checkpoint['epoch']}")
        print(f"最佳验证损失: {self.best_val_loss:.6f}")

class ImageAutoEncoderTrainer(AutoEncoderTrainer):
    """图像AutoEncoder专用训练器"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def train_epoch(self) -> float:
        """图像训练epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (data, _) in enumerate(self.train_loader):
            data = data.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            
            if hasattr(self.model, 'use_vae') and self.model.use_vae:
                reconstructed, mu, logvar = self.model(data)
                reconstruction_loss = self.criterion(reconstructed, data)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = reconstruction_loss + 0.1 * kl_loss
            else:
                reconstructed = self.model.reconstruct(data)
                loss = self.criterion(reconstructed, data)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # 打印批次进度
            if (batch_idx + 1) % 100 == 0:
                print(f"  批次 [{batch_idx+1}/{len(self.train_loader)}], "
                      f"损失: {loss.item():.6f}")
        
        return total_loss / len(self.train_loader)

class TextAutoEncoderTrainer(AutoEncoderTrainer):
    """文本AutoEncoder专用训练器"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 文本特定的设置
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略padding token
    
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (data, _) in enumerate(self.train_loader):
            data = data.to(self.device)
            
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 前向传播
            if hasattr(self.model, 'use_vae') and self.model.use_vae:
                # VAE模型
                reconstructed, mu, logvar = self.model(data)
                # 文本重建损失：将输出展平并计算交叉熵
                batch_size, seq_len, vocab_size = reconstructed.size()
                reconstructed_flat = reconstructed.view(-1, vocab_size)
                target_flat = data.view(-1)
                reconstruction_loss = self.criterion(reconstructed_flat, target_flat)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = reconstruction_loss + 0.1 * kl_loss
            else:
                # 标准AutoEncoder
                reconstructed = self.model.reconstruct(data)
                # 文本重建损失：将输出展平并计算交叉熵
                batch_size, seq_len, vocab_size = reconstructed.size()
                reconstructed_flat = reconstructed.view(-1, vocab_size)
                target_flat = data.view(-1)
                loss = self.criterion(reconstructed_flat, target_flat)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # 打印批次进度
            if (batch_idx + 1) % 100 == 0:
                print(f"  批次 [{batch_idx + 1}/{len(self.train_loader)}], 损失: {loss.item():.6f}")
        
        return total_loss / len(self.train_loader)
    
    def validate_epoch(self) -> float:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for data, _ in self.val_loader:
                data = data.to(self.device)
                
                if hasattr(self.model, 'use_vae') and self.model.use_vae:
                    reconstructed, mu, logvar = self.model(data)
                    # 文本重建损失：将输出展平并计算交叉熵
                    batch_size, seq_len, vocab_size = reconstructed.size()
                    reconstructed_flat = reconstructed.view(-1, vocab_size)
                    target_flat = data.view(-1)
                    reconstruction_loss = self.criterion(reconstructed_flat, target_flat)
                    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = reconstruction_loss + 0.1 * kl_loss
                else:
                    reconstructed = self.model.reconstruct(data)
                    # 文本重建损失：将输出展平并计算交叉熵
                    batch_size, seq_len, vocab_size = reconstructed.size()
                    reconstructed_flat = reconstructed.view(-1, vocab_size)
                    target_flat = data.view(-1)
                    loss = self.criterion(reconstructed_flat, target_flat)
                
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def evaluate_model(self, test_loader: DataLoader) -> Dict[str, Any]:
        """文本AutoEncoder专用评估方法"""
        self.model.eval()
        
        all_reconstructed = []
        all_original = []
        all_latent_vectors = []
        
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(self.device)
                
                # 获取重建结果
                if hasattr(self.model, 'use_vae') and self.model.use_vae:
                    reconstructed, mu, logvar = self.model(data)
                    latent_vectors = mu
                else:
                    reconstructed = self.model.reconstruct(data)
                    latent_vectors = self.model.get_latent_vectors(data)
                
                # 文本数据：将词汇概率转换为重建的序列
                # reconstructed: (batch_size, seq_len, vocab_size)
                reconstructed_indices = torch.argmax(reconstructed, dim=-1)
                
                all_reconstructed.append(reconstructed_indices.cpu())
                all_original.append(data.cpu())
                all_latent_vectors.append(latent_vectors.cpu())
        
        # 合并所有批次
        all_reconstructed = torch.cat(all_reconstructed, dim=0)
        all_original = torch.cat(all_original, dim=0)
        all_latent_vectors = torch.cat(all_latent_vectors, dim=0)
        
        # 生成评估报告
        evaluation_report = generate_evaluation_report(
            all_original, all_reconstructed, all_latent_vectors
        )
        
        # 保存潜在向量
        vectors_path = self.results_dir / "latent_vectors.npy"
        save_vectors(all_latent_vectors, str(vectors_path))
        
        # 可视化重建结果
        self.visualize_reconstructions(all_original, all_reconstructed)
        
        return evaluation_report

def create_trainer(model: nn.Module,
                  train_loader: DataLoader,
                  val_loader: DataLoader,
                  model_type: str = "image",
                  **kwargs) -> AutoEncoderTrainer:
    """
    创建训练器的便捷函数
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        model_type: 模型类型
        **kwargs: 其他参数
        
    Returns:
        训练器实例
    """
    if model_type == "image":
        return ImageAutoEncoderTrainer(model, train_loader, val_loader, **kwargs)
    elif model_type == "text":
        return TextAutoEncoderTrainer(model, train_loader, val_loader, **kwargs)
    else:
        return AutoEncoderTrainer(model, train_loader, val_loader, **kwargs)
