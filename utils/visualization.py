"""
可视化工具模块
用于展示AutoEncoder的训练过程、潜在空间分布和重建结果
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import umap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def plot_training_curves(train_losses: List[float], 
                        val_losses: List[float],
                        save_path: Optional[str] = None,
                        title: str = "训练曲线") -> None:
    """
    绘制训练和验证损失曲线
    
    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        save_path: 保存路径
        title: 图表标题
    """
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('训练轮次', fontsize=12)
    plt.ylabel('损失值', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_latent_space(latent_vectors: np.ndarray, 
                     labels: Optional[np.ndarray] = None,
                     method: str = "umap",
                     save_path: Optional[str] = None,
                     title: str = "潜在空间可视化") -> None:
    """
    可视化潜在空间分布
    
    Args:
        latent_vectors: 潜在向量 (N, latent_dim)
        labels: 标签数组
        method: 降维方法 ("umap", "tsne", "pca")
        save_path: 保存路径
        title: 图表标题
    """
    if method == "umap":
        reducer = umap.UMAP(n_components=2, random_state=42)
        coords = reducer.fit_transform(latent_vectors)
    elif method == "tsne":
        reducer = TSNE(n_components=2, random_state=42)
        coords = reducer.fit_transform(latent_vectors)
    elif method == "pca":
        reducer = PCA(n_components=2)
        coords = reducer.fit_transform(latent_vectors)
    else:
        raise ValueError(f"不支持的降维方法: {method}")
    
    plt.figure(figsize=(12, 8))
    
    if labels is not None:
        unique_labels = np.unique(labels)
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(coords[mask, 0], coords[mask, 1], 
                       c=[colors[i]], label=f'类别 {label}', 
                       alpha=0.7, s=30)
        plt.legend()
    else:
        plt.scatter(coords[:, 0], coords[:, 1], alpha=0.7, s=30)
    
    plt.title(f"{title} - {method.upper()}", fontsize=16, fontweight='bold')
    plt.xlabel(f'{method.upper()} 维度 1', fontsize=12)
    plt.ylabel(f'{method.upper()} 维度 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_reconstructions(original: torch.Tensor, 
                        reconstructed: torch.Tensor,
                        num_samples: int = 8,
                        save_path: Optional[str] = None,
                        title: str = "原始图像 vs 重建图像") -> None:
    """
    对比显示原始数据和重建数据
    
    Args:
        original: 原始数据张量
        reconstructed: 重建数据张量
        num_samples: 显示的样本数量
        save_path: 保存路径
        title: 图表标题
    """
    # 转换为numpy数组
    if torch.is_tensor(original):
        original = original.detach().cpu().numpy()
    if torch.is_tensor(reconstructed):
        reconstructed = reconstructed.detach().cpu().numpy()
    
    # 限制样本数量
    num_samples = min(num_samples, len(original))
    
    fig, axes = plt.subplots(2, num_samples, figsize=(2*num_samples, 4))
    
    for i in range(num_samples):
        # 原始数据
        if len(original.shape) == 3:  # 单通道图像
            axes[0, i].imshow(original[i].squeeze(), cmap='gray')
        elif len(original.shape) == 4:  # 多通道图像
            if original.shape[1] == 1:  # 单通道
                axes[0, i].imshow(original[i, 0], cmap='gray')
            else:  # 多通道
                axes[0, i].imshow(np.transpose(original[i], (1, 2, 0)))
        
        axes[0, i].set_title(f'原始 {i+1}', fontsize=10)
        axes[0, i].axis('off')
        
        # 重建数据
        if len(reconstructed.shape) == 3:
            axes[1, i].imshow(reconstructed[i].squeeze(), cmap='gray')
        elif len(reconstructed.shape) == 4:
            if reconstructed.shape[1] == 1:
                axes[1, i].imshow(reconstructed[i, 0], cmap='gray')
            else:
                axes[1, i].imshow(np.transpose(reconstructed[i], (1, 2, 0)))
        
        axes[1, i].set_title(f'重建 {i+1}', fontsize=10)
        axes[1, i].axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_vector_distribution(vectors: np.ndarray,
                           save_path: Optional[str] = None,
                           title: str = "向量分布统计") -> None:
    """
    分析潜在向量的分布特征
    
    Args:
        vectors: 潜在向量数组
        save_path: 保存路径
        title: 图表标题
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 向量范数分布
    norms = np.linalg.norm(vectors, axis=1)
    axes[0, 0].hist(norms, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('向量范数分布', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('范数值')
    axes[0, 0].set_ylabel('频次')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 向量维度分布
    mean_values = np.mean(vectors, axis=0)
    std_values = np.std(vectors, axis=0)
    dimensions = range(vectors.shape[1])
    
    axes[0, 1].errorbar(dimensions, mean_values, yerr=std_values, 
                        fmt='o-', capsize=5, capthick=2)
    axes[0, 1].set_title('各维度均值和标准差', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('向量维度')
    axes[0, 1].set_ylabel('值')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 相关性热力图
    corr_matrix = np.corrcoef(vectors.T)
    im = axes[1, 0].imshow(corr_matrix, cmap='coolwarm', aspect='auto')
    axes[1, 0].set_title('向量维度相关性', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('维度索引')
    axes[1, 0].set_ylabel('维度索引')
    plt.colorbar(im, ax=axes[1, 0])
    
    # 向量值分布
    axes[1, 1].hist(vectors.flatten(), bins=100, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[1, 1].set_title('向量值分布', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('向量值')
    axes[1, 1].set_ylabel('频次')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def create_interactive_latent_space(latent_vectors: np.ndarray,
                                  labels: Optional[np.ndarray] = None,
                                  hover_data: Optional[Dict[str, Any]] = None,
                                  save_path: Optional[str] = None) -> go.Figure:
    """
    创建交互式潜在空间可视化
    
    Args:
        latent_vectors: 潜在向量
        labels: 标签
        hover_data: 悬停显示的数据
        save_path: 保存路径
        
    Returns:
        Plotly图形对象
    """
    # 使用UMAP降维
    reducer = umap.UMAP(n_components=2, random_state=42)
    coords = reducer.fit_transform(latent_vectors)
    
    # 准备悬停数据
    if hover_data is None:
        hover_data = {}
    
    if labels is not None:
        hover_data['标签'] = labels
    
    # 创建DataFrame用于Plotly
    import pandas as pd
    df = pd.DataFrame({
        'UMAP_1': coords[:, 0],
        'UMAP_2': coords[:, 1],
        **hover_data
    })
    
    # 创建散点图
    if labels is not None:
        fig = px.scatter(df, x='UMAP_1', y='UMAP_2', 
                        color='标签' if '标签' in df.columns else None,
                        hover_data=hover_data,
                        title="交互式潜在空间可视化")
    else:
        fig = px.scatter(df, x='UMAP_1', y='UMAP_2',
                        hover_data=hover_data,
                        title="交互式潜在空间可视化")
    
    fig.update_layout(
        width=800,
        height=600,
        title_x=0.5,
        font=dict(size=12)
    )
    
    if save_path:
        fig.write_html(save_path)
    
    return fig

def plot_training_metrics(metrics: Dict[str, List[float]],
                         save_path: Optional[str] = None) -> None:
    """
    绘制多种训练指标
    
    Args:
        metrics: 指标字典，键为指标名，值为指标值列表
        save_path: 保存路径
    """
    num_metrics = len(metrics)
    fig, axes = plt.subplots(1, num_metrics, figsize=(5*num_metrics, 5))
    
    if num_metrics == 1:
        axes = [axes]
    
    for i, (metric_name, values) in enumerate(metrics.items()):
        epochs = range(1, len(values) + 1)
        axes[i].plot(epochs, values, 'b-', linewidth=2)
        axes[i].set_title(f'{metric_name}', fontsize=14, fontweight='bold')
        axes[i].set_xlabel('训练轮次')
        axes[i].set_ylabel(metric_name)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
