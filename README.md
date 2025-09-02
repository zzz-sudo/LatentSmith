# AutoEncoder 多领域编码解码项目

## 项目简介
本项目实现了一个多领域的AutoEncoder系统，包含图像、文本、音频和表格数据的编码解码功能。通过不同的编码器（Encoder）和解码器（Decoder）架构，展示深度学习在不同数据类型上的特征提取和重建能力。

## 项目结构
```
autoEncoder/
├── README.md                 # 项目说明文档
├── requirements.txt          # 依赖包列表
├── main.py                  # 主程序入口
├── models/                  # 模型定义目录
│   ├── __init__.py
│   ├── image_autoencoder.py # 图像AutoEncoder
│   ├── text_autoencoder.py  # 文本AutoEncoder
│   ├── audio_autoencoder.py # 音频AutoEncoder
│   └── csv_autoencoder.py   # 表格数据AutoEncoder
├── data/                    # 数据目录
│   ├── __init__.py
│   ├── image_data.py        # 图像数据加载
│   ├── text_data.py         # 文本数据加载
│   ├── audio_data.py        # 音频数据加载
│   └── csv_data.py          # 表格数据加载
├── utils/                   # 工具函数目录
│   ├── __init__.py
│   ├── visualization.py     # 可视化工具
│   ├── metrics.py           # 评估指标
│   └── vector_storage.py    # 向量存储工具
├── config/                  # 配置文件目录
│   └── config.py            # 全局配置
└── results/                 # 结果输出目录
    ├── vectors/             # 编码向量存储
    ├── reconstructions/     # 重建结果
    └── visualizations/      # 可视化结果
```

## 核心概念说明

### Encoder（编码器）
- **作用**: 将输入数据压缩到低维潜在空间，提取关键特征
- **输出**: 固定维度的向量表示（latent vector）
- **应用场景**: 
  - 图像：将图像压缩为128维向量
  - 文本：将句子压缩为64维向量
  - 音频：将音频片段压缩为256维向量
  - 表格：将特征压缩为32维向量

### Decoder（解码器）
- **作用**: 从潜在向量重建原始数据
- **输入**: Encoder输出的潜在向量
- **输出**: 重建后的数据，尽可能接近原始输入

## 技术架构

### 图像AutoEncoder
- **Encoder**: CNN卷积层 + 全连接层
- **Decoder**: 全连接层 + 转置卷积层
- **数据集**: MNIST手写数字数据集

### 文本AutoEncoder
- **Encoder**: LSTM + 注意力机制
- **Decoder**: LSTM + 注意力机制
- **数据集**: IMDB电影评论数据集

### 音频AutoEncoder
- **Encoder**: 1D卷积 + LSTM
- **Decoder**: LSTM + 1D转置卷积
- **数据集**: LibriSpeech语音数据集

### 表格数据AutoEncoder
- **Encoder**: 全连接神经网络
- **Decoder**: 全连接神经网络
- **数据集**: 波士顿房价数据集

## 使用流程

1. **环境准备**: 确保Python 3.9和PyTorch GPU环境已安装
2. **数据下载**: 运行相应模块自动下载公开数据集到本地
3. **模型训练**: 分别训练各个领域的AutoEncoder
4. **特征提取**: 使用训练好的Encoder提取数据特征向量
5. **数据重建**: 使用Decoder从特征向量重建原始数据
6. **结果分析**: 查看重建质量、特征分布等可视化结果

## 运行方式

```bash
# 安装依赖
pip install -r requirements.txt

# 运行主程序
python main.py

# 单独运行某个模块
python models/image_autoencoder.py
python models/text_autoencoder.py
python models/audio_autoencoder.py
python models/csv_autoencoder.py
```

## 预期结果

- 每个领域都能成功提取有意义的特征向量
- 重建数据与原始数据具有较高的相似度
- 不同类别的数据在潜在空间中能够有效分离
- 可视化结果清晰展示编码解码过程

## 技术特点

- 使用PyTorch深度学习框架
- 支持GPU加速训练
- 模块化设计，易于扩展
- 完整的评估指标和可视化
- 向量特征持久化存储
