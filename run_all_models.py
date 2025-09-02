"""
运行所有AutoEncoder模型的脚本
展示图像、文本、音频和CSV数据的编码解码过程
"""

import torch
import numpy as np
from pathlib import Path
import time
from datetime import datetime

# 导入项目模块
from config.config import *
from data.image_data import ImageDataLoader
from data.text_data import TextDataLoader
from data.audio_data import AudioDataLoader
from data.csv_data import CSVDataLoader

from models.image_autoencoder import ImageAutoEncoder
from models.text_autoencoder import TextAutoEncoder
from models.audio_autoencoder import AudioAutoEncoder
from models.csv_autoencoder import CSVAutoEncoder

from trainer import AutoEncoderTrainer, create_trainer
from utils.visualization import plot_latent_space, plot_vector_distribution
from utils.vector_storage import save_vectors

def run_image_autoencoder():
    """运行图像AutoEncoder"""
    print("\n" + "="*60)
    print("运行图像AutoEncoder (MNIST数据集)")
    print("="*60)
    
    # 数据加载
    print("1. 加载MNIST图像数据...")
    image_loader = ImageDataLoader(
        data_dir=str(DATA_DIR),
        batch_size=IMAGE_CONFIG['batch_size'],
        image_size=IMAGE_CONFIG['image_size']
    )
    
    train_loader, val_loader, test_loader = image_loader.get_data_loaders()
    
    # 创建模型
    print("2. 创建图像AutoEncoder模型...")
    model = ImageAutoEncoder(
        input_channels=IMAGE_CONFIG['channels'],
        hidden_dims=IMAGE_CONFIG['hidden_dims'],
        latent_dim=IMAGE_CONFIG['latent_dim'],
        image_size=IMAGE_CONFIG['image_size']
    )
    
    # 训练模型
    print("3. 训练图像AutoEncoder...")
    trainer = AutoEncoderTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        learning_rate=IMAGE_CONFIG['learning_rate']
    )
    
    training_history = trainer.train(
        epochs=min(IMAGE_CONFIG['epochs'], 20),  # 限制训练轮数用于演示
        save_interval=5,
        early_stopping_patience=10
    )
    
    # 评估和可视化
    print("4. 评估模型性能...")
    evaluation_report = trainer.evaluate_model(test_loader)
    
    # 保存潜在向量
    model.eval()
    all_latent_vectors = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(DEVICE)
            latent_vectors = model.get_latent_vectors(data)
            all_latent_vectors.append(latent_vectors.cpu())
            all_labels.append(labels)
    
    all_latent_vectors = torch.cat(all_latent_vectors, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    # 保存向量
    vectors_path = VECTORS_DIR / "image_latent_vectors.npy"
    save_vectors(all_latent_vectors, str(vectors_path))
    
    print(f"图像AutoEncoder完成！潜在向量已保存到: {vectors_path}")
    return evaluation_report

def run_text_autoencoder():
    """运行文本AutoEncoder"""
    print("\n" + "="*60)
    print("运行文本AutoEncoder (IMDB数据集)")
    print("="*60)
    
    # 数据加载
    print("1. 加载IMDB文本数据...")
    text_loader = TextDataLoader(
        data_dir=str(DATA_DIR),
        batch_size=TEXT_CONFIG['batch_size'],
        max_length=TEXT_CONFIG['max_length'],
        vocab_size=TEXT_CONFIG['vocab_size']
    )
    
    train_loader, val_loader, test_loader = text_loader.get_data_loaders()
    
    # 创建模型
    print("2. 创建文本AutoEncoder模型...")
    model = TextAutoEncoder(
        vocab_size=text_loader.vocab_size,
        embedding_dim=TEXT_CONFIG['embedding_dim'],
        hidden_dim=TEXT_CONFIG['hidden_dim'],
        latent_dim=TEXT_CONFIG['latent_dim'],
        max_length=TEXT_CONFIG['max_length']
    )
    
    # 训练模型
    print("3. 训练文本AutoEncoder...")
    trainer = create_trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_type="text",
        device=DEVICE,
        learning_rate=TEXT_CONFIG['learning_rate']
    )
    
    training_history = trainer.train(
        epochs=min(TEXT_CONFIG['epochs'], 15),  # 限制训练轮数
        save_interval=5,
        early_stopping_patience=8
    )
    
    # 评估和可视化
    print("4. 评估模型性能...")
    evaluation_report = trainer.evaluate_model(test_loader)
    
    # 保存潜在向量
    model.eval()
    all_latent_vectors = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(DEVICE)
            latent_vectors = model.get_latent_vectors(data)
            all_latent_vectors.append(latent_vectors.cpu())
            all_labels.append(labels)
    
    all_latent_vectors = torch.cat(all_latent_vectors, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    # 保存向量
    vectors_path = VECTORS_DIR / "text_latent_vectors.npy"
    save_vectors(all_latent_vectors, str(vectors_path))
    
    print(f"文本AutoEncoder完成！潜在向量已保存到: {vectors_path}")
    return evaluation_report

def run_audio_autoencoder():
    """运行音频AutoEncoder"""
    print("\n" + "="*60)
    print("运行音频AutoEncoder (合成音频数据)")
    print("="*60)
    
    # 数据加载
    print("1. 加载音频数据...")
    audio_loader = AudioDataLoader(
        data_dir=str(DATA_DIR),
        batch_size=AUDIO_CONFIG['batch_size'],
        sample_rate=AUDIO_CONFIG['sample_rate'],
        duration=AUDIO_CONFIG['duration'],
        n_mels=AUDIO_CONFIG['n_mels'],
        n_frames=AUDIO_CONFIG['n_frames']
    )
    
    train_loader, val_loader, test_loader = audio_loader.get_data_loaders()
    
    # 创建模型
    print("2. 创建音频AutoEncoder模型...")
    model = AudioAutoEncoder(
        input_channels=1,
        hidden_dims=[32, 64, 128],
        latent_dim=AUDIO_CONFIG['latent_dim'],
        n_mels=AUDIO_CONFIG['n_mels'],
        n_frames=AUDIO_CONFIG['n_frames']
    )
    
    # 训练模型
    print("3. 训练音频AutoEncoder...")
    trainer = AutoEncoderTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        learning_rate=AUDIO_CONFIG['learning_rate']
    )
    
    training_history = trainer.train(
        epochs=min(AUDIO_CONFIG['epochs'], 20),  # 限制训练轮数
        save_interval=5,
        early_stopping_patience=10
    )
    
    # 评估和可视化
    print("4. 评估模型性能...")
    evaluation_report = trainer.evaluate_model(test_loader)
    
    # 保存潜在向量
    model.eval()
    all_latent_vectors = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(DEVICE)
            latent_vectors = model.get_latent_vectors(data)
            all_latent_vectors.append(latent_vectors.cpu())
            all_labels.append(labels)
    
    all_latent_vectors = torch.cat(all_latent_vectors, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    # 保存向量
    vectors_path = VECTORS_DIR / "audio_latent_vectors.npy"
    save_vectors(all_latent_vectors, str(vectors_path))
    
    print(f"音频AutoEncoder完成！潜在向量已保存到: {vectors_path}")
    return evaluation_report

def run_csv_autoencoder():
    """运行CSV AutoEncoder"""
    print("\n" + "="*60)
    print("运行CSV AutoEncoder (波士顿房价数据集)")
    print("="*60)
    
    # 数据加载
    print("1. 加载波士顿房价数据...")
    csv_loader = CSVDataLoader(
        data_dir=str(DATA_DIR),
        batch_size=CSV_CONFIG['batch_size']
    )
    
    train_loader, val_loader, test_loader = csv_loader.get_data_loaders()
    
    # 创建模型
    print("2. 创建CSV AutoEncoder模型...")
    model = CSVAutoEncoder(
        input_dim=csv_loader.feature_dim,
        hidden_dims=CSV_CONFIG['hidden_dims'],
        latent_dim=CSV_CONFIG['latent_dim'],
        dropout=CSV_CONFIG['dropout']
    )
    
    # 训练模型
    print("3. 训练CSV AutoEncoder...")
    trainer = AutoEncoderTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        learning_rate=CSV_CONFIG['learning_rate']
    )
    
    training_history = trainer.train(
        epochs=min(CSV_CONFIG['epochs'], 50),  # 限制训练轮数
        save_interval=10,
        early_stopping_patience=15
    )
    
    # 评估和可视化
    print("4. 评估模型性能...")
    evaluation_report = trainer.evaluate_model(test_loader)
    
    # 保存潜在向量
    model.eval()
    all_latent_vectors = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(DEVICE)
            latent_vectors = model.get_latent_vectors(data)
            all_latent_vectors.append(latent_vectors.cpu())
            all_labels.append(labels)
    
    all_latent_vectors = torch.cat(all_latent_vectors, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    # 保存向量
    vectors_path = VECTORS_DIR / "csv_latent_vectors.npy"
    save_vectors(all_latent_vectors, str(vectors_path))
    
    print(f"CSV AutoEncoder完成！潜在向量已保存到: {vectors_path}")
    return evaluation_report

def main():
    """主函数"""
    print("=" * 80)
    print("AutoEncoder多领域编码解码项目 - 完整运行")
    print("=" * 80)
    
    # 设置随机种子
    torch.manual_seed(TRAINING_CONFIG['random_seed'])
    np.random.seed(TRAINING_CONFIG['random_seed'])
    
    # 检查设备
    print(f"使用设备: {DEVICE}")
    
    # 存储所有结果
    all_results = {}
    
    try:
        # 1. 运行图像AutoEncoder
        all_results['image'] = run_image_autoencoder()
        
        # 2. 运行文本AutoEncoder
        all_results['text'] = run_text_autoencoder()
        
        # 3. 运行音频AutoEncoder
        all_results['audio'] = run_audio_autoencoder()
        
        # 4. 运行CSV AutoEncoder
        all_results['csv'] = run_csv_autoencoder()
        
        # 5. 生成总结报告
        print("\n" + "="*80)
        print("所有模型训练完成！生成总结报告...")
        print("="*80)
        
        summary = {
            'project_name': 'AutoEncoder多领域编码解码项目',
            'timestamp': datetime.now().isoformat(),
            'device': DEVICE,
            'results': all_results
        }
        
        # 保存总结报告
        summary_path = RESULTS_DIR / "all_models_summary.json"
        import json
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"总结报告已保存到: {summary_path}")
        
        # 显示结果对比
        print("\n模型性能对比:")
        print("-" * 60)
        for model_name, result in all_results.items():
            if 'reconstruction_quality' in result:
                mse_loss = result['reconstruction_quality']['mse_loss']
                psnr = result['reconstruction_quality']['psnr']
                compression_ratio = result['reconstruction_quality']['compression_ratio']
                print(f"{model_name.upper():<15} | MSE: {mse_loss:.6f} | PSNR: {psnr:.2f} dB | 压缩比: {compression_ratio:.2f}")
        
        print("\n项目完成！所有领域的AutoEncoder都已训练完成。")
        print("潜在向量已保存到vectors目录，可用于进一步分析。")
        
    except Exception as e:
        print(f"\n运行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"\n程序执行出错: {e}")
        import traceback
        traceback.print_exc()
