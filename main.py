"""
AutoEncoder项目主程序
整合所有模块，运行图像AutoEncoder训练和评估
"""

import torch
import numpy as np
from pathlib import Path
import json
import time
from datetime import datetime

# 导入项目模块
from config.config import *
from data.image_data import ImageDataLoader
from models.image_autoencoder import ImageAutoEncoder
from trainer import ImageAutoEncoderTrainer
from utils.visualization import plot_latent_space, plot_vector_distribution
from utils.vector_storage import save_vectors

def main():
    """主函数"""
    print("=" * 60)
    print("AutoEncoder多领域编码解码项目")
    print("=" * 60)
    
    # 设置随机种子
    torch.manual_seed(TRAINING_CONFIG['random_seed'])
    np.random.seed(TRAINING_CONFIG['random_seed'])
    
    # 检查设备
    device = DEVICE
    print(f"使用设备: {device}")
    
    # 1. 数据加载
    print("\n1. 加载图像数据...")
    image_loader = ImageDataLoader(
        data_dir=str(DATA_DIR),
        batch_size=IMAGE_CONFIG['batch_size'],
        image_size=IMAGE_CONFIG['image_size']
    )
    
    # 获取数据加载器
    train_loader, val_loader, test_loader = image_loader.get_data_loaders()
    
    # 显示数据信息
    data_info = image_loader.get_data_info()
    print(f"数据集信息: {data_info}")
    
    # 可视化样本数据
    print("可视化样本数据...")
    image_loader.visualize_samples(
        num_samples=8,
        save_path=str(VISUALIZATIONS_DIR / "mnist_samples.png")
    )
    
    # 显示类别分布
    print("显示类别分布...")
    image_loader.plot_class_distribution(
        save_path=str(VISUALIZATIONS_DIR / "class_distribution.png")
    )
    
    # 2. 创建模型
    print("\n2. 创建图像AutoEncoder模型...")
    model = ImageAutoEncoder(
        input_channels=IMAGE_CONFIG['channels'],
        hidden_dims=IMAGE_CONFIG['hidden_dims'],
        latent_dim=IMAGE_CONFIG['latent_dim'],
        image_size=IMAGE_CONFIG['image_size'],
        use_vae=False  # 使用标准AutoEncoder
    )
    
    # 显示模型信息
    model_info = model.get_model_info()
    print(f"模型信息: {model_info}")
    
    # 3. 创建训练器
    print("\n3. 创建训练器...")
    trainer = ImageAutoEncoderTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=IMAGE_CONFIG['learning_rate'],
        weight_decay=1e-5
    )
    
    # 4. 训练模型
    print("\n4. 开始训练模型...")
    start_time = time.time()
    
    training_history = trainer.train(
        epochs=IMAGE_CONFIG['epochs'],
        save_interval=TRAINING_CONFIG['save_interval'],
        early_stopping_patience=TRAINING_CONFIG['early_stopping_patience']
    )
    
    training_time = time.time() - start_time
    print(f"\n训练完成！总用时: {training_time:.2f}秒")
    
    # 5. 评估模型
    print("\n5. 评估模型性能...")
    evaluation_report = trainer.evaluate_model(test_loader)
    
    # 保存评估报告
    report_path = RESULTS_DIR / "evaluation_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(evaluation_report, f, indent=2, ensure_ascii=False)
    
    print(f"评估报告已保存到: {report_path}")
    print(f"重建质量 - MSE损失: {evaluation_report['reconstruction_quality']['mse_loss']:.6f}")
    print(f"重建质量 - PSNR: {evaluation_report['reconstruction_quality']['psnr']:.2f} dB")
    print(f"压缩比: {evaluation_report['reconstruction_quality']['compression_ratio']:.2f}")
    
    # 6. 可视化潜在空间
    print("\n6. 可视化潜在空间...")
    
    # 获取测试数据的潜在向量
    model.eval()
    all_latent_vectors = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            latent_vectors = model.get_latent_vectors(data)
            all_latent_vectors.append(latent_vectors.cpu())
            all_labels.append(labels)
    
    all_latent_vectors = torch.cat(all_latent_vectors, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    # 保存潜在向量
    vectors_path = VECTORS_DIR / "image_latent_vectors.npy"
    save_vectors(
        all_latent_vectors, 
        str(vectors_path),
        metadata={
            'model_type': 'ImageAutoEncoder',
            'latent_dim': IMAGE_CONFIG['latent_dim'],
            'dataset': 'MNIST',
            'num_samples': len(all_latent_vectors),
            'created_time': datetime.now().isoformat()
        }
    )
    print(f"潜在向量已保存到: {vectors_path}")
    
    # 使用UMAP可视化潜在空间
    print("使用UMAP可视化潜在空间...")
    plot_latent_space(
        all_latent_vectors,
        labels=all_labels,
        method="umap",
        save_path=str(VISUALIZATIONS_DIR / "latent_space_umap.png"),
        title="MNIST潜在空间分布 - UMAP"
    )
    
    # 使用t-SNE可视化潜在空间
    print("使用t-SNE可视化潜在空间...")
    plot_latent_space(
        all_latent_vectors,
        labels=all_labels,
        method="tsne",
        save_path=str(VISUALIZATIONS_DIR / "latent_space_tsne.png"),
        title="MNIST潜在空间分布 - t-SNE"
    )
    
    # 分析向量分布
    print("分析潜在向量分布...")
    plot_vector_distribution(
        all_latent_vectors,
        save_path=str(VISUALIZATIONS_DIR / "vector_distribution.png"),
        title="MNIST潜在向量分布统计"
    )
    
    # 7. 生成总结报告
    print("\n7. 生成项目总结报告...")
    
    summary = {
        'project_name': 'AutoEncoder多领域编码解码项目',
        'timestamp': datetime.now().isoformat(),
        'training_time_seconds': training_time,
        'model_config': IMAGE_CONFIG,
        'training_config': TRAINING_CONFIG,
        'data_info': data_info,
        'model_info': model_info,
        'training_history': training_history,
        'evaluation_results': evaluation_report,
        'output_files': {
            'model': str(RESULTS_DIR / "final_model.pth"),
            'vectors': str(vectors_path),
            'evaluation_report': str(report_path),
            'visualizations': [
                str(VISUALIZATIONS_DIR / "mnist_samples.png"),
                str(VISUALIZATIONS_DIR / "class_distribution.png"),
                str(VISUALIZATIONS_DIR / "training_curves.png"),
                str(VISUALIZATIONS_DIR / "reconstructions.png"),
                str(VISUALIZATIONS_DIR / "latent_space_umap.png"),
                str(VISUALIZATIONS_DIR / "latent_space_tsne.png"),
                str(VISUALIZATIONS_DIR / "vector_distribution.png")
            ]
        }
    }
    
    # 保存总结报告
    summary_path = RESULTS_DIR / "project_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"项目总结报告已保存到: {summary_path}")
    
    # 8. 显示结果
    print("\n" + "=" * 60)
    print("项目执行完成！")
    print("=" * 60)
    print(f"训练轮次: {len(training_history['train_losses'])}")
    print(f"最终训练损失: {training_history['train_losses'][-1]:.6f}")
    print(f"最终验证损失: {training_history['val_losses'][-1]:.6f}")
    print(f"最佳验证损失: {training_history['best_val_loss']:.6f}")
    print(f"潜在向量维度: {IMAGE_CONFIG['latent_dim']}")
    print(f"压缩比: {evaluation_report['reconstruction_quality']['compression_ratio']:.2f}")
    print(f"重建质量(PSNR): {evaluation_report['reconstruction_quality']['psnr']:.2f} dB")
    
    print(f"\n结果文件位置:")
    print(f"  模型文件: {RESULTS_DIR}")
    print(f"  潜在向量: {VECTORS_DIR}")
    print(f"  可视化结果: {VISUALIZATIONS_DIR}")
    print(f"  评估报告: {report_path}")
    print(f"  项目总结: {summary_path}")
    
    print("\n下一步可以:")
    print("1. 查看可视化结果了解模型性能")
    print("2. 分析潜在向量的分布特征")
    print("3. 尝试其他数据类型的AutoEncoder")
    print("4. 调整模型参数优化性能")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"\n程序执行出错: {e}")
        import traceback
        traceback.print_exc()
