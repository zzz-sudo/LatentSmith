"""
模型定义包
包含各种数据类型的AutoEncoder模型
"""

from .image_autoencoder import *
from .text_autoencoder import *
from .audio_autoencoder import *
from .csv_autoencoder import *

__all__ = [
    'ImageAutoEncoder',
    'TextAutoEncoder',
    'AudioAutoEncoder', 
    'CSVAutoEncoder'
]
