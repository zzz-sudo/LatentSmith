"""
向量存储工具模块
用于保存和加载AutoEncoder编码器输出的潜在向量
"""

import numpy as np
import pickle
import h5py
import json
from pathlib import Path
from typing import Dict, Any, Union, Optional
import torch
from datetime import datetime

class VectorStorage:
    """向量存储管理类"""
    
    def __init__(self, storage_dir: Union[str, Path], format: str = "numpy"):
        """
        初始化向量存储
        
        Args:
            storage_dir: 存储目录路径
            format: 存储格式 ("numpy", "pickle", "h5py")
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.format = format
        
    def save_vectors(self, 
                    vectors: Union[np.ndarray, torch.Tensor], 
                    metadata: Optional[Dict[str, Any]] = None,
                    filename: Optional[str] = None) -> str:
        """
        保存向量到文件
        
        Args:
            vectors: 要保存的向量 (numpy数组或PyTorch张量)
            metadata: 元数据字典
            filename: 文件名，如果为None则自动生成
            
        Returns:
            保存的文件路径
        """
        # 转换为numpy数组
        if torch.is_tensor(vectors):
            vectors = vectors.detach().cpu().numpy()
        
        # 生成文件名
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"vectors_{timestamp}.{self.format}"
        
        file_path = self.storage_dir / filename
        
        # 根据格式保存
        if self.format == "numpy":
            if metadata:
                np.savez_compressed(file_path, vectors=vectors, metadata=metadata)
            else:
                np.save(file_path, vectors)
                
        elif self.format == "pickle":
            data = {"vectors": vectors}
            if metadata:
                data["metadata"] = metadata
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)
                
        elif self.format == "h5py":
            with h5py.File(file_path, 'w') as f:
                f.create_dataset('vectors', data=vectors, compression='gzip')
                if metadata:
                    for key, value in metadata.items():
                        if isinstance(value, (str, int, float)):
                            f.attrs[key] = value
                        else:
                            f.attrs[key] = str(value)
        
        return str(file_path)
    
    def load_vectors(self, filename: str) -> tuple:
        """
        从文件加载向量
        
        Args:
            filename: 文件名
            
        Returns:
            (vectors, metadata) 元组
        """
        file_path = self.storage_dir / filename
        
        if self.format == "numpy":
            if file_path.suffix == '.npz':
                data = np.load(file_path)
                vectors = data['vectors']
                metadata = data.get('metadata', None)
            else:
                vectors = np.load(file_path)
                metadata = None
                
        elif self.format == "pickle":
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
                vectors = data['vectors']
                metadata = data.get('metadata', None)
                
        elif self.format == "h5py":
            with h5py.File(file_path, 'r') as f:
                vectors = f['vectors'][:]
                metadata = dict(f.attrs) if f.attrs else None
        
        return vectors, metadata
    
    def list_vectors(self) -> list:
        """列出所有保存的向量文件"""
        if self.format == "numpy":
            pattern = "*.npy" if not self.format == "numpy" else "*.npz"
        elif self.format == "pickle":
            pattern = "*.pkl"
        elif self.format == "h5py":
            pattern = "*.h5"
        else:
            pattern = "*"
            
        return list(self.storage_dir.glob(pattern))
    
    def get_vector_info(self, filename: str) -> Dict[str, Any]:
        """获取向量文件信息"""
        file_path = self.storage_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        info = {
            "filename": filename,
            "file_size": file_path.stat().st_size,
            "created_time": datetime.fromtimestamp(file_path.stat().st_ctime),
            "modified_time": datetime.fromtimestamp(file_path.stat().st_mtime)
        }
        
        # 加载向量获取形状信息
        try:
            vectors, metadata = self.load_vectors(filename)
            info["vector_shape"] = vectors.shape
            info["vector_dtype"] = str(vectors.dtype)
            info["metadata"] = metadata
        except Exception as e:
            info["error"] = str(e)
        
        return info

def save_vectors(vectors: Union[np.ndarray, torch.Tensor], 
                filepath: Union[str, Path],
                metadata: Optional[Dict[str, Any]] = None,
                format: str = "numpy") -> str:
    """
    快速保存向量的便捷函数
    
    Args:
        vectors: 要保存的向量
        filepath: 保存路径
        metadata: 元数据
        format: 保存格式
        
    Returns:
        保存的文件路径
    """
    storage = VectorStorage(Path(filepath).parent, format)
    filename = Path(filepath).name
    return storage.save_vectors(vectors, metadata, filename)

def load_vectors(filepath: Union[str, Path], format: str = "numpy") -> tuple:
    """
    快速加载向量的便捷函数
    
    Args:
        filepath: 文件路径
        format: 文件格式
        
    Returns:
        (vectors, metadata) 元组
    """
    storage = VectorStorage(Path(filepath).parent, format)
    filename = Path(filepath).name
    return storage.load_vectors(filename)

def vector_similarity(vec1: np.ndarray, vec2: np.ndarray, metric: str = "cosine") -> float:
    """
    计算两个向量的相似度
    
    Args:
        vec1: 第一个向量
        vec2: 第二个向量
        metric: 相似度度量方法 ("cosine", "euclidean", "manhattan")
        
    Returns:
        相似度分数
    """
    if metric == "cosine":
        # 余弦相似度
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return dot_product / (norm1 * norm2)
    
    elif metric == "euclidean":
        # 欧几里得距离 (转换为相似度)
        distance = np.linalg.norm(vec1 - vec2)
        return 1 / (1 + distance)
    
    elif metric == "manhattan":
        # 曼哈顿距离 (转换为相似度)
        distance = np.sum(np.abs(vec1 - vec2))
        return 1 / (1 + distance)
    
    else:
        raise ValueError(f"不支持的相似度度量方法: {metric}")
