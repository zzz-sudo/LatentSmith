"""
文本数据加载模块
使用IMDB电影评论数据集进行文本AutoEncoder训练
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
import re
from collections import Counter
import json

class TextDataset(Dataset):
    """文本数据集类"""
    
    def __init__(self, texts: List[str], labels: List[int], vocab: Dict[str, int], max_length: int):
        """
        初始化文本数据集
        
        Args:
            texts: 文本列表
            labels: 标签列表
            vocab: 词汇表
            max_length: 最大序列长度
        """
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # 文本预处理和编码
        encoded = self.encode_text(text)
        
        return torch.tensor(encoded, dtype=torch.long), label
    
    def encode_text(self, text: str) -> List[int]:
        """将文本编码为数字序列"""
        # 简单的文本预处理
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        words = text.split()
        
        # 编码单词
        encoded = []
        for word in words[:self.max_length]:
            if word in self.vocab:
                encoded.append(self.vocab[word])
            else:
                encoded.append(self.vocab['<UNK>'])  # 未知词
        
        # 填充到固定长度
        while len(encoded) < self.max_length:
            encoded.append(self.vocab['<PAD>'])  # 填充词
        
        return encoded

class TextDataLoader:
    """文本数据加载器类"""
    
    def __init__(self, 
                 data_dir: str = "./data",
                 batch_size: int = 32,
                 max_length: int = 200,
                 vocab_size: int = 10000,
                 download: bool = True):
        """
        初始化文本数据加载器
        
        Args:
            data_dir: 数据存储目录
            batch_size: 批次大小
            max_length: 最大序列长度
            vocab_size: 词汇表大小
            download: 是否下载数据
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.download = download
        
        # 创建数据目录
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载数据集
        self._load_datasets()
        
    def _load_datasets(self):
        """加载IMDB数据集"""
        print("正在加载IMDB数据集...")
        
        # 这里使用简化的IMDB数据加载
        # 在实际应用中，可以使用torchtext或datasets库
        self._create_sample_data()
        
        # 构建词汇表
        self._build_vocabulary()
        
        # 创建数据集
        self._create_datasets()
        
        print(f"训练集大小: {len(self.train_dataset)}")
        print(f"验证集大小: {len(self.val_dataset)}")
        print(f"测试集大小: {len(self.test_dataset)}")
        print(f"词汇表大小: {len(self.vocab)}")
    
    def _create_sample_data(self):
        """创建示例数据（实际应用中替换为真实数据加载）"""
        # 示例评论数据
        sample_texts = [
            "This movie was absolutely fantastic and I loved every minute of it",
            "Terrible film, waste of time and money",
            "Great acting and wonderful storyline",
            "Boring and predictable plot",
            "Amazing cinematography and special effects",
            "Poor dialogue and weak characters",
            "Excellent direction and pacing",
            "Disappointing ending ruined the whole movie",
            "Incredible performance by the lead actor",
            "Slow and tedious, couldn't finish watching",
            "Hilarious comedy with great jokes",
            "Dramatic masterpiece that moved me to tears",
            "Action-packed adventure with stunning visuals",
            "Romantic story that touched my heart",
            "Mystery thriller that kept me guessing",
            "Horror film that was genuinely scary",
            "Documentary that was very informative",
            "Animation that was beautiful and creative",
            "Sci-fi movie with interesting concepts",
            "Historical drama that was educational"
        ]
        
        # 示例标签（1=正面，0=负面）
        sample_labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        
        # 扩展数据集
        self.texts = sample_texts * 100  # 扩展到2000个样本
        self.labels = sample_labels * 100
        
        # 随机打乱
        indices = np.random.permutation(len(self.texts))
        self.texts = [self.texts[i] for i in indices]
        self.labels = [self.labels[i] for i in indices]
    
    def _build_vocabulary(self):
        """构建词汇表"""
        # 统计词频
        word_counts = Counter()
        for text in self.texts:
            text = text.lower()
            text = re.sub(r'[^\w\s]', '', text)
            words = text.split()
            word_counts.update(words)
        
        # 选择最常见的词
        most_common = word_counts.most_common(self.vocab_size - 2)  # 保留2个特殊词
        
        # 构建词汇表
        self.vocab = {'<PAD>': 0, '<UNK>': 1}  # 特殊词
        for word, _ in most_common:
            self.vocab[word] = len(self.vocab)
        
        # 反向映射
        self.idx_to_word = {idx: word for word, idx in self.vocab.items()}
    
    def _create_datasets(self):
        """创建数据集"""
        # 划分数据集
        total_size = len(self.texts)
        train_size = int(0.7 * total_size)
        val_size = int(0.15 * total_size)
        test_size = total_size - train_size - val_size
        
        train_texts = self.texts[:train_size]
        train_labels = self.labels[:train_size]
        
        val_texts = self.texts[train_size:train_size + val_size]
        val_labels = self.labels[train_size:train_size + val_size]
        
        test_texts = self.texts[train_size + val_size:]
        test_labels = self.labels[train_size + val_size:]
        
        # 创建数据集对象
        self.train_dataset = TextDataset(train_texts, train_labels, self.vocab, self.max_length)
        self.val_dataset = TextDataset(val_texts, val_labels, self.vocab, self.max_length)
        self.test_dataset = TextDataset(test_texts, test_labels, self.vocab, self.max_length)
    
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
    
    def decode_text(self, encoded: torch.Tensor) -> List[str]:
        """
        将编码的序列解码为文本
        
        Args:
            encoded: 编码的序列
            
        Returns:
            解码后的文本列表
        """
        texts = []
        for seq in encoded:
            words = []
            for idx in seq:
                if idx.item() == self.vocab['<PAD>']:
                    break
                word = self.idx_to_word[idx.item()]
                if word not in ['<PAD>', '<UNK>']:
                    words.append(word)
            texts.append(' '.join(words))
        return texts
    
    def get_data_info(self) -> dict:
        """获取数据集信息"""
        info = {
            'dataset_name': 'IMDB (Sample)',
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset),
            'test_size': len(self.test_dataset),
            'vocab_size': len(self.vocab),
            'max_length': self.max_length,
            'num_classes': 2,
            'data_dir': str(self.data_dir)
        }
        return info
    
    def get_class_distribution(self) -> dict:
        """获取类别分布"""
        class_counts = {}
        for label in self.labels:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        return class_counts
    
    def plot_class_distribution(self, save_path: Optional[str] = None):
        """绘制类别分布图"""
        class_counts = self.get_class_distribution()
        
        plt.figure(figsize=(8, 6))
        classes = ['负面', '正面']
        counts = [class_counts.get(0, 0), class_counts.get(1, 0)]
        
        bars = plt.bar(classes, counts, color=['red', 'green'], alpha=0.7, edgecolor='black')
        plt.xlabel('情感类别', fontsize=12)
        plt.ylabel('样本数量', fontsize=12)
        plt.title('IMDB数据集类别分布', fontsize=16, fontweight='bold')
        
        # 在柱状图上添加数值标签
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

def create_text_data_loader(data_dir: str = "./data",
                          batch_size: int = 32,
                          max_length: int = 200,
                          vocab_size: int = 10000) -> TextDataLoader:
    """
    创建文本数据加载器的便捷函数
    
    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        max_length: 最大序列长度
        vocab_size: 词汇表大小
        
    Returns:
        TextDataLoader实例
    """
    return TextDataLoader(
        data_dir=data_dir,
        batch_size=batch_size,
        max_length=max_length,
        vocab_size=vocab_size
    )
