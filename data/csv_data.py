"""
CSV数据加载模块
使用加州房价数据集进行表格数据AutoEncoder训练
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, List
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

class CSVDataset(Dataset):
    """CSV数据集类"""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        初始化CSV数据集
        
        Args:
            features: 特征数组
            labels: 标签数组
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class CSVDataLoader:
    """CSV数据加载器类"""
    
    def __init__(self, 
                 data_dir: str = "./data",
                 batch_size: int = 32,
                 test_size: float = 0.2,
                 val_size: float = 0.2,
                 random_state: int = 42):
        """
        初始化CSV数据加载器
        
        Args:
            data_dir: 数据存储目录
            batch_size: 批次大小
            test_size: 测试集比例
            val_size: 验证集比例
            random_state: 随机种子
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        
        # 创建数据目录
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据预处理器
        self.feature_scaler = StandardScaler()
        self.label_scaler = MinMaxScaler()
        
        # 加载数据集
        self._load_datasets()
        
    def _load_datasets(self):
        """加载加州房价数据集"""
        print("正在加载加州房价数据集...")
        
        # 加载数据集
        california = fetch_california_housing()
        features = california.data
        labels = california.target.reshape(-1, 1)
        feature_names = california.feature_names
        
        print(f"原始数据形状: {features.shape}")
        print(f"特征名称: {feature_names}")
        
        # 数据预处理
        features_scaled = self.feature_scaler.fit_transform(features)
        labels_scaled = self.label_scaler.fit_transform(labels)
        
        # 划分数据集
        X_temp, X_test, y_temp, y_test = train_test_split(
            features_scaled, labels_scaled, 
            test_size=self.test_size, 
            random_state=self.random_state
        )
        
        val_size_adjusted = self.val_size / (1 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, 
            test_size=val_size_adjusted, 
            random_state=self.random_state
        )
        
        # 创建数据集对象
        self.train_dataset = CSVDataset(X_train, y_train)
        self.val_dataset = CSVDataset(X_val, y_val)
        self.test_dataset = CSVDataset(X_test, y_test)
        
        # 保存特征信息
        self.feature_names = feature_names
        self.feature_dim = features.shape[1]
        self.label_dim = labels.shape[1]
        
        print(f"训练集大小: {len(self.train_dataset)}")
        print(f"验证集大小: {len(self.val_dataset)}")
        print(f"测试集大小: {len(self.test_dataset)}")
        print(f"特征维度: {self.feature_dim}")
        print(f"标签维度: {self.label_dim}")
    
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
    
    def inverse_transform_features(self, features_scaled: np.ndarray) -> np.ndarray:
        """
        将标准化的特征转换回原始尺度
        
        Args:
            features_scaled: 标准化的特征
            
        Returns:
            原始尺度的特征
        """
        return self.feature_scaler.inverse_transform(features_scaled)
    
    def inverse_transform_labels(self, labels_scaled: np.ndarray) -> np.ndarray:
        """
        将标准化的标签转换回原始尺度
        
        Args:
            labels_scaled: 标准化的标签
            
        Returns:
            原始尺度的标签
        """
        return self.label_scaler.inverse_transform(labels_scaled)
    
    def get_data_info(self) -> dict:
        """获取数据集信息"""
        info = {
            'dataset_name': 'California Housing',
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset),
            'test_size': len(self.test_dataset),
            'feature_dim': self.feature_dim,
            'label_dim': self.label_dim,
            'feature_names': self.feature_names.tolist(),
            'data_dir': str(self.data_dir)
        }
        return info
    
    def get_feature_statistics(self) -> dict:
        """获取特征统计信息"""
        # 获取原始数据
        california = fetch_california_housing()
        features = california.data
        labels = california.target
        
        stats = {}
        for i, name in enumerate(california.feature_names):
            stats[name] = {
                'mean': float(np.mean(features[:, i])),
                'std': float(np.std(features[:, i])),
                'min': float(np.min(features[:, i])),
                'max': float(np.max(features[:, i])),
                'median': float(np.median(features[:, i]))
            }
        
        # 标签统计
        stats['MEDV'] = {
            'mean': float(np.mean(labels)),
            'std': float(np.std(labels)),
            'min': float(np.min(labels)),
            'max': float(np.max(labels)),
            'median': float(np.median(labels))
        }
        
        return stats
    
    def plot_feature_distributions(self, save_path: Optional[str] = None):
        """绘制特征分布图"""
        california = fetch_california_housing()
        features = california.data
        feature_names = california.feature_names
        
        n_features = len(feature_names)
        n_cols = 4
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        axes = axes.ravel()
        
        for i, (name, feature_data) in enumerate(zip(feature_names, features.T)):
            axes[i].hist(feature_data, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(f'{name}', fontsize=12, fontweight='bold')
            axes[i].set_xlabel('值')
            axes[i].set_ylabel('频次')
            axes[i].grid(True, alpha=0.3)
        
        # 隐藏多余的子图
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('加州房价数据集特征分布', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_price_distribution(self, save_path: Optional[str] = None):
        """绘制房价分布图"""
        california = fetch_california_housing()
        prices = california.target
        
        plt.figure(figsize=(10, 6))
        
        plt.hist(prices, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
        plt.xlabel('房价 (十万美元)', fontsize=12)
        plt.ylabel('频次', fontsize=12)
        plt.title('加州房价分布', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # 添加统计信息
        mean_price = np.mean(prices)
        median_price = np.median(prices)
        plt.axvline(mean_price, color='red', linestyle='--', label=f'均值: ${mean_price:.1f}0万')
        plt.axvline(median_price, color='blue', linestyle='--', label=f'中位数: ${median_price:.1f}0万')
        plt.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_correlations(self, save_path: Optional[str] = None):
        """绘制特征相关性热力图"""
        california = fetch_california_housing()
        features = california.data
        feature_names = california.feature_names
        
        # 添加房价列
        all_data = np.column_stack([features, california.target])
        all_names = list(feature_names) + ['MEDV']
        
        # 计算相关性矩阵
        corr_matrix = np.corrcoef(all_data.T)
        
        plt.figure(figsize=(12, 10))
        im = plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        
        # 设置坐标轴标签
        plt.xticks(range(len(all_names)), all_names, rotation=45, ha='right')
        plt.yticks(range(len(all_names)), all_names)
        
        # 添加相关性数值
        for i in range(len(all_names)):
            for j in range(len(all_names)):
                plt.text(j, i, f'{corr_matrix[i, j]:.2f}', 
                        ha='center', va='center', fontsize=8)
        
        plt.title('加州房价数据集特征相关性', fontsize=16, fontweight='bold')
        plt.colorbar(im, shrink=0.8)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

def create_csv_data_loader(data_dir: str = "./data",
                          batch_size: int = 32,
                          test_size: float = 0.2,
                          val_size: float = 0.2) -> CSVDataLoader:
    """
    创建CSV数据加载器的便捷函数
    
    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        test_size: 测试集比例
        val_size: 验证集比例
        
    Returns:
        CSVDataLoader实例
    """
    return CSVDataLoader(
        data_dir=data_dir,
        batch_size=batch_size,
        test_size=test_size,
        val_size=val_size
    )