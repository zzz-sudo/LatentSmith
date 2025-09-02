"""
评估指标模块
用于计算AutoEncoder的各种性能指标
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from typing import Union, Optional, Tuple
import math

def calculate_reconstruction_loss(original: torch.Tensor, 
                                reconstructed: torch.Tensor, 
                                loss_type: str = "mse") -> float:
    """
    计算重建损失
    
    Args:
        original: 原始数据
        reconstructed: 重建数据
        loss_type: 损失类型 ("mse", "mae", "bce")
        
    Returns:
        重建损失值
    """
    # 检查数据类型，如果是整数序列（文本数据），使用序列准确率
    if original.dtype in [torch.long, torch.int32, torch.int64]:
        # 对于文本数据，计算序列准确率
        correct = (original == reconstructed).float()
        # 忽略padding token (0)
        mask = (original != 0).float()
        if mask.sum() > 0:
            accuracy = (correct * mask).sum() / mask.sum()
            return (1.0 - accuracy).item()  # 返回错误率作为损失
        else:
            return 0.0
    
    # 对于连续数据，使用原有的损失函数
    if loss_type == "mse":
        return F.mse_loss(reconstructed, original).item()
    elif loss_type == "mae":
        return F.l1_loss(reconstructed, original).item()
    elif loss_type == "bce":
        # 对于二值数据使用二元交叉熵
        return F.binary_cross_entropy(reconstructed, original).item()
    else:
        raise ValueError(f"不支持的损失类型: {loss_type}")

def calculate_kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> float:
    """
    计算KL散度（用于VAE）
    
    Args:
        mu: 均值向量
        logvar: 对数方差向量
        
    Returns:
        KL散度值
    """
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()).item()

def calculate_psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """
    计算峰值信噪比 (Peak Signal-to-Noise Ratio)
    
    Args:
        original: 原始数据
        reconstructed: 重建数据
        
    Returns:
        PSNR值 (dB)
    """
    mse = F.mse_loss(reconstructed, original).item()
    if mse == 0:
        return float('inf')
    
    # 假设数据范围在[0, 1]
    max_pixel = 1.0
    psnr = 20 * math.log10(max_pixel / math.sqrt(mse))
    return psnr

def calculate_ssim(original: torch.Tensor, 
                   reconstructed: torch.Tensor,
                   window_size: int = 11) -> float:
    """
    计算结构相似性指数 (Structural Similarity Index)
    
    Args:
        original: 原始数据
        reconstructed: 重建数据
        window_size: 窗口大小
        
    Returns:
        SSIM值
    """
    # 简化的SSIM计算
    # 在实际应用中，建议使用专门的SSIM库如pytorch-msssim
    
    # 转换为numpy进行计算
    if torch.is_tensor(original):
        original = original.detach().cpu().numpy()
    if torch.is_tensor(reconstructed):
        reconstructed = reconstructed.detach().cpu().numpy()
    
    # 计算均值
    mu1 = np.mean(original)
    mu2 = np.mean(reconstructed)
    
    # 计算方差
    sigma1_sq = np.var(original)
    sigma2_sq = np.var(reconstructed)
    
    # 计算协方差
    sigma12 = np.mean((original - mu1) * (reconstructed - mu2))
    
    # SSIM参数
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # 计算SSIM
    numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)
    
    ssim = numerator / denominator
    return ssim

def calculate_latent_space_quality(latent_vectors: np.ndarray,
                                 labels: Optional[np.ndarray] = None) -> dict:
    """
    评估潜在空间质量
    
    Args:
        latent_vectors: 潜在向量
        labels: 标签（用于监督评估）
        
    Returns:
        质量指标字典
    """
    metrics = {}
    
    # 向量分布统计
    metrics['mean_norm'] = np.mean(np.linalg.norm(latent_vectors, axis=1))
    metrics['std_norm'] = np.std(np.linalg.norm(latent_vectors, axis=1))
    metrics['sparsity'] = np.mean(latent_vectors == 0)
    
    # 向量维度利用率
    active_dims = np.sum(np.std(latent_vectors, axis=0) > 0.01)
    metrics['dimension_utilization'] = active_dims / latent_vectors.shape[1]
    
    # 如果有标签，计算聚类质量
    if labels is not None:
        try:
            metrics['silhouette_score'] = silhouette_score(latent_vectors, labels)
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(latent_vectors, labels)
        except:
            metrics['silhouette_score'] = None
            metrics['calinski_harabasz_score'] = None
    
    return metrics

def calculate_compression_ratio(original_shape: tuple, latent_dim: int) -> float:
    """
    计算压缩比
    
    Args:
        original_shape: 原始数据形状
        latent_shape: 潜在向量维度
        
    Returns:
        压缩比
    """
    original_size = np.prod(original_shape)
    compressed_size = latent_dim
    return original_size / compressed_size

def calculate_information_retention(original: torch.Tensor,
                                  reconstructed: torch.Tensor,
                                  latent_vectors: torch.Tensor) -> dict:
    """
    计算信息保留程度
    
    Args:
        original: 原始数据
        reconstructed: 重建数据
        latent_vectors: 潜在向量
        
    Returns:
        信息保留指标字典
    """
    metrics = {}
    
    # 检查数据类型，判断是否为文本数据
    is_text_data = original.dtype in [torch.long, torch.int32, torch.int64]
    
    if is_text_data:
        # 文本数据：使用序列准确率指标
        text_metrics = calculate_text_sequence_accuracy(original, reconstructed)
        metrics.update(text_metrics)
        
        # 重建质量（使用错误率）
        metrics['reconstruction_error'] = calculate_reconstruction_loss(original, reconstructed, "mse")
        
        # 对于文本数据，PSNR和SSIM不适用
        metrics['psnr'] = float('nan')
        metrics['ssim'] = float('nan')
    else:
        # 连续数据：使用原有的指标
        metrics['mse_loss'] = calculate_reconstruction_loss(original, reconstructed, "mse")
        metrics['mae_loss'] = calculate_reconstruction_loss(original, reconstructed, "mae")
        metrics['psnr'] = calculate_psnr(original, reconstructed)
        metrics['ssim'] = calculate_ssim(original, reconstructed)
    
    # 压缩效率（适用于所有数据类型）
    original_size = original.numel()
    latent_size = latent_vectors.numel()
    metrics['compression_ratio'] = original_size / latent_size
    
    # 信息密度
    if is_text_data:
        # 对于文本数据，使用token准确率作为信息密度
        metrics['information_density'] = text_metrics['token_accuracy']
    else:
        # 对于连续数据，使用PSNR
        metrics['information_density'] = metrics['psnr'] / latent_vectors.shape[1]
    
    return metrics

def calculate_diversity_score(latent_vectors: np.ndarray) -> float:
    """
    计算潜在向量的多样性分数
    
    Args:
        latent_vectors: 潜在向量
        
    Returns:
        多样性分数
    """
    # 计算所有向量对之间的平均距离
    n_vectors = len(latent_vectors)
    if n_vectors < 2:
        return 0.0
    
    total_distance = 0
    count = 0
    
    for i in range(n_vectors):
        for j in range(i + 1, n_vectors):
            distance = np.linalg.norm(latent_vectors[i] - latent_vectors[j])
            total_distance += distance
            count += 1
    
    return total_distance / count if count > 0 else 0.0

def calculate_reconstruction_accuracy(original: torch.Tensor,
                                   reconstructed: torch.Tensor,
                                   threshold: float = 0.1) -> float:
    """
    计算重建准确率（基于阈值）
    
    Args:
        original: 原始数据
        reconstructed: 重建数据
        threshold: 误差阈值
        
    Returns:
        准确率
    """
    if torch.is_tensor(original):
        original = original.detach().cpu().numpy()
    if torch.is_tensor(reconstructed):
        reconstructed = reconstructed.detach().cpu().numpy()
    
    # 计算相对误差
    relative_error = np.abs(original - reconstructed) / (np.abs(original) + 1e-8)
    
    # 计算在阈值内的比例
    accuracy = np.mean(relative_error <= threshold)
    return accuracy

def calculate_feature_importance(latent_vectors: np.ndarray,
                               labels: Optional[np.ndarray] = None) -> np.ndarray:
    """
    计算潜在特征的重要性
    
    Args:
        latent_vectors: 潜在向量
        labels: 标签（可选）
        
    Returns:
        特征重要性数组
    """
    if labels is not None:
        # 基于标签计算特征重要性
        from sklearn.feature_selection import mutual_info_regression
        importance = mutual_info_regression(latent_vectors, labels)
    else:
        # 基于方差计算特征重要性
        importance = np.var(latent_vectors, axis=0)
    
    return importance

def generate_evaluation_report(original: torch.Tensor,
                             reconstructed: torch.Tensor,
                             latent_vectors: torch.Tensor,
                             labels: Optional[np.ndarray] = None) -> dict:
    """
    生成完整的评估报告
    
    Args:
        original: 原始数据
        reconstructed: 重建数据
        latent_vectors: 潜在向量
        labels: 标签
        
    Returns:
        评估报告字典
    """
    def convert_to_serializable(obj):
        """将numpy类型转换为Python原生类型"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    report = {}
    
    # 基本信息
    report['data_shape'] = list(original.shape)
    report['latent_dim'] = int(latent_vectors.shape[1])
    report['num_samples'] = int(len(original))
    
    # 重建质量
    reconstruction_quality = calculate_information_retention(
        original, reconstructed, latent_vectors
    )
    report['reconstruction_quality'] = convert_to_serializable(reconstruction_quality)
    
    # 潜在空间质量
    if torch.is_tensor(latent_vectors):
        latent_np = latent_vectors.detach().cpu().numpy()
    else:
        latent_np = latent_vectors
    
    latent_space_quality = calculate_latent_space_quality(latent_np, labels)
    report['latent_space_quality'] = convert_to_serializable(latent_space_quality)
    
    # 多样性
    diversity_score = calculate_diversity_score(latent_np)
    report['diversity_score'] = convert_to_serializable(diversity_score)
    
    # 特征重要性
    feature_importance = calculate_feature_importance(latent_np, labels)
    report['feature_importance'] = convert_to_serializable(feature_importance)
    
    # 压缩效率
    report['compression_efficiency'] = {
        'compression_ratio': convert_to_serializable(report['reconstruction_quality']['compression_ratio']),
        'information_density': convert_to_serializable(report['reconstruction_quality']['information_density'])
    }
    
    return report

def calculate_text_sequence_accuracy(original: torch.Tensor, 
                                   reconstructed: torch.Tensor,
                                   ignore_padding: bool = True) -> dict:
    """
    计算文本序列的准确率指标
    
    Args:
        original: 原始文本序列 (batch_size, seq_len)
        reconstructed: 重建文本序列 (batch_size, seq_len)
        ignore_padding: 是否忽略padding token
        
    Returns:
        包含各种准确率指标的字典
    """
    if original.dtype not in [torch.long, torch.int32, torch.int64]:
        raise ValueError("文本序列准确率计算需要整数类型的张量")
    
    # 转换为numpy进行计算
    if torch.is_tensor(original):
        original_np = original.detach().cpu().numpy()
    else:
        original_np = original
        
    if torch.is_tensor(reconstructed):
        reconstructed_np = reconstructed.detach().cpu().numpy()
    else:
        reconstructed_np = reconstructed
    
    batch_size, seq_len = original_np.shape
    
    # 计算序列级别的准确率
    sequence_correct = np.all(original_np == reconstructed_np, axis=1)
    sequence_accuracy = np.mean(sequence_correct)
    
    # 计算token级别的准确率
    if ignore_padding:
        # 忽略padding token (0)
        mask = (original_np != 0)
        if mask.sum() > 0:
            token_correct = (original_np == reconstructed_np) & mask
            token_accuracy = token_correct.sum() / mask.sum()
        else:
            token_accuracy = 0.0
    else:
        token_correct = (original_np == reconstructed_np)
        token_accuracy = token_correct.mean()
    
    # 计算每个序列的平均准确率
    per_sequence_accuracy = []
    for i in range(batch_size):
        if ignore_padding:
            seq_mask = (original_np[i] != 0)
            if seq_mask.sum() > 0:
                seq_acc = ((original_np[i] == reconstructed_np[i]) & seq_mask).sum() / seq_mask.sum()
            else:
                seq_acc = 0.0
        else:
            seq_acc = (original_np[i] == reconstructed_np[i]).mean()
        per_sequence_accuracy.append(seq_acc)
    
    # 计算编辑距离（Levenshtein距离）
    edit_distances = []
    for i in range(min(batch_size, 100)):  # 限制计算数量以提高性能
        orig_seq = original_np[i]
        recon_seq = reconstructed_np[i]
        
        if ignore_padding:
            # 移除padding token
            orig_seq = orig_seq[orig_seq != 0]
            recon_seq = recon_seq[recon_seq != 0]
        
        # 简化的编辑距离计算
        if len(orig_seq) == 0 and len(recon_seq) == 0:
            edit_dist = 0
        elif len(orig_seq) == 0:
            edit_dist = len(recon_seq)
        elif len(recon_seq) == 0:
            edit_dist = len(orig_seq)
        else:
            # 计算不同token的数量
            min_len = min(len(orig_seq), len(recon_seq))
            edit_dist = sum(1 for j in range(min_len) if orig_seq[j] != recon_seq[j])
            edit_dist += abs(len(orig_seq) - len(recon_seq))
        
        edit_distances.append(edit_dist)
    
    avg_edit_distance = np.mean(edit_distances) if edit_distances else 0.0
    
    return {
        'sequence_accuracy': float(sequence_accuracy),
        'token_accuracy': float(token_accuracy),
        'per_sequence_accuracy': [float(acc) for acc in per_sequence_accuracy],
        'avg_edit_distance': float(avg_edit_distance),
        'min_edit_distance': float(min(edit_distances)) if edit_distances else 0.0,
        'max_edit_distance': float(max(edit_distances)) if edit_distances else 0.0
    }
