"""
图像数据加载模块
使用MNIST手写数字数据集进行AutoEncoder训练
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple, Optional
import os

class ImageDataLoader:
    """图像数据加载器类"""
    
    def __init__(self, 
                 data_dir: str = "./data",
                 batch_size: int = 64,
                 image_size: int = 28,
                 download: bool = True):
        """
        初始化图像数据加载器
        
        Args:
            data_dir: 数据存储目录
            batch_size: 批次大小
            image_size: 图像尺寸
            download: 是否下载数据
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.image_size = image_size
        self.download = download
        
        # 创建数据目录
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 定义数据变换
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            # 归一化到[0, 1]范围
        ])
        
        # 加载数据集
        self._load_datasets()
        
    def _load_datasets(self):
        """加载MNIST数据集"""
        print("正在加载MNIST数据集...")
        
        # 训练集
        self.train_dataset = torchvision.datasets.MNIST(
            root=str(self.data_dir),
            train=True,
            download=self.download,
            transform=self.transform
        )
        
        # 测试集
        self.test_dataset = torchvision.datasets.MNIST(
            root=str(self.data_dir),
            train=False,
            download=self.download,
            transform=self.transform
        )
        
        print(f"训练集大小: {len(self.train_dataset)}")
        print(f"测试集大小: {len(self.test_dataset)}")
        
        # 划分训练集和验证集
        train_size = int(0.8 * len(self.train_dataset))
        val_size = len(self.train_dataset) - train_size
        
        self.train_dataset, self.val_dataset = random_split(
            self.train_dataset, [train_size, val_size]
        )
        
        print(f"训练集: {len(self.train_dataset)}, 验证集: {len(self.val_dataset)}")
        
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
            num_workers=2,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        return train_loader, val_loader, test_loader
    
    def get_sample_batch(self, batch_size: int = 8) -> torch.Tensor:
        """
        获取样本批次用于可视化
        
        Args:
            batch_size: 批次大小
            
        Returns:
            样本张量
        """
        sample_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        sample_batch, _ = next(iter(sample_loader))
        return sample_batch
    
    def visualize_samples(self, num_samples: int = 8, save_path: Optional[str] = None):
        """
        可视化样本数据
        
        Args:
            num_samples: 样本数量
            save_path: 保存路径
        """
        sample_batch = self.get_sample_batch(num_samples)
        
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(num_samples):
            img = sample_batch[i].squeeze().numpy()
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(f'样本 {i+1}')
            axes[i].axis('off')
        
        plt.suptitle('MNIST数据集样本', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def get_data_info(self) -> dict:
        """获取数据集信息"""
        info = {
            'dataset_name': 'MNIST',
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset),
            'test_size': len(self.test_dataset),
            'image_size': self.image_size,
            'channels': 1,
            'num_classes': 10,
            'data_dir': str(self.data_dir)
        }
        return info
    
    def get_class_distribution(self) -> dict:
        """获取类别分布"""
        # 统计训练集中的类别分布
        class_counts = {}
        for _, label in self.train_dataset:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        return class_counts
    
    def plot_class_distribution(self, save_path: Optional[str] = None):
        """绘制类别分布图"""
        class_counts = self.get_class_distribution()
        
        plt.figure(figsize=(10, 6))
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        
        bars = plt.bar(classes, counts, color='skyblue', edgecolor='black')
        plt.xlabel('数字类别', fontsize=12)
        plt.ylabel('样本数量', fontsize=12)
        plt.title('MNIST数据集类别分布', fontsize=16, fontweight='bold')
        plt.xticks(classes)
        
        # 在柱状图上添加数值标签
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

def create_image_data_loader(data_dir: str = "./data",
                           batch_size: int = 64,
                           image_size: int = 28) -> ImageDataLoader:
    """
    创建图像数据加载器的便捷函数
    
    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        image_size: 图像尺寸
        
    Returns:
        ImageDataLoader实例
    """
    return ImageDataLoader(
        data_dir=data_dir,
        batch_size=batch_size,
        image_size=image_size
    )
