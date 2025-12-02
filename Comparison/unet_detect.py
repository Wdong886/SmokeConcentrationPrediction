import os
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
import warnings
import torch.nn as nn
import time
import psutil
import numpy as np

warnings.filterwarnings('ignore')

# 配置参数
MODEL_PATH = "../results/unet_concentration/best_unet_concentration_model.pth"  # 训练好的模型路径
IMAGE_FOLDER = "../data/Camera2/output_frames1"  # 待预测图像的文件夹路径
OUTPUT_CSV = "../results/detect/unet_predictions.csv"  # 输出CSV文件路径
EFFICIENCY_REPORT = "../results/detect/unet_efficiency_report.txt"  # 效率报告路径
IMG_SIZE = 320
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_LOG_LABEL = True  # 必须与训练时一致

# 图像预处理（与验证集相同）
transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# 效率监控函数
def get_memory_usage():
    """获取当前内存使用情况"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    return {
        'rss_mb': memory_info.rss / 1024 / 1024,  # 物理内存
        'vms_mb': memory_info.vms / 1024 / 1024,  # 虚拟内存
    }


def get_gpu_memory_usage():
    """获取GPU内存使用情况（如果可用）"""
    if torch.cuda.is_available():
        return {
            'allocated_mb': torch.cuda.memory_allocated() / 1024 / 1024,
            'cached_mb': torch.cuda.memory_reserved() / 1024 / 1024,
        }
    return None


def safe_text(text):
    """替换Unicode字符为ASCII兼容字符"""
    return (text
            .replace('✓', '[OK]')
            .replace('⚠', '[WARNING]')
            .replace('○', '[GOOD]')
            .replace('△', '[ACCEPTABLE]'))


# 预测数据集类
class PredictionDataset(Dataset):
    def __init__(self, image_folder, transform=None):
        self.image_folder = image_folder
        self.transform = transform
        self.image_files = [f for f in os.listdir(image_folder)
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        # 按文件名排序，确保顺序一致
        self.image_files.sort()

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_folder, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, img_name


# U-Net模型定义（必须与训练时完全一致）
class UNetConcentrationEstimator(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, dropout=0.3):
        super().__init__()

        # 编码器 (下采样)
        self.enc1 = self._block(in_channels, base_channels)
        self.enc2 = self._block(base_channels, base_channels * 2)
        self.enc3 = self._block(base_channels * 2, base_channels * 4)
        self.enc4 = self._block(base_channels * 4, base_channels * 8)

        # 下采样
        self.pool = nn.MaxPool2d(2)

        # 瓶颈层
        self.bottleneck = self._block(base_channels * 8, base_channels * 16)

        # 解码器 (上采样)
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, kernel_size=2, stride=2)
        self.dec4 = self._block(base_channels * 16, base_channels * 8)

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = self._block(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = self._block(base_channels * 2, base_channels)

        # 全局特征提取和回归头
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.regression_head = nn.Sequential(
            nn.Linear(base_channels, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def _block(self, in_channels, out_channels):
        """基础卷积块"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 编码器路径
        e1 = self.enc1(x)  # [B, 64, H, W]
        e2 = self.enc2(self.pool(e1))  # [B, 128, H/2, W/2]
        e3 = self.enc3(self.pool(e2))  # [B, 256, H/4, W/4]
        e4 = self.enc4(self.pool(e3))  # [B, 512, H/8, W/8]

        # 瓶颈层
        bottleneck = self.bottleneck(self.pool(e4))  # [B, 1024, H/16, W/16]

        # 解码器路径 (使用跳跃连接)
        d4 = self.up4(bottleneck)  # [B, 512, H/8, W/8]
        d4 = torch.cat([d4, e4], dim=1)  # 跳跃连接
        d4 = self.dec4(d4)

        d3 = self.up3(d4)  # [B, 256, H/4, W/4]
        d3 = torch.cat([d3, e3], dim=1)  # 跳跃连接
        d3 = self.dec3(d3)

        d2 = self.up2(d3)  # [B, 128, H/2, W/2]
        d2 = torch.cat([d2, e2], dim=1)  # 跳跃连接
        d2 = self.dec2(d2)

        d1 = self.up1(d2)  # [B, 64, H, W]
        d1 = torch.cat([d1, e1], dim=1)  # 跳跃连接
        d1 = self.dec1(d1)  # [B, 64, H, W]

        # 全局特征提取和回归
        global_feat = self.global_pool(d1)  # [B, 64, 1, 1]
        global_feat = global_feat.view(global_feat.size(0), -1)  # [B, 64]
        concentration = self.regression_head(global_feat)  # [B, 1]

        return concentration


def generate_efficiency_report(total_images, total_time, time_breakdown, inference_stats, memory_stats, device,
                               output_path):
    """生成详细的效率报告"""

    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("U-NET CONCENTRATION ESTIMATION EFFICIENCY REPORT")
    report_lines.append("=" * 60)
    report_lines.append(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Device: {device}")
    report_lines.append(f"Total images processed: {total_images}")
    report_lines.append(f"Image size: {IMG_SIZE}x{IMG_SIZE}")
    report_lines.append("")

    # 总体统计
    report_lines.append("OVERALL STATISTICS:")
    report_lines.append(f"  Total processing time: {total_time:.2f} seconds")
    report_lines.append(f"  Overall throughput: {total_images / total_time:.2f} images/second")
    report_lines.append("")

    # 时间细分
    report_lines.append("TIME BREAKDOWN:")
    for stage, time_taken in time_breakdown.items():
        percentage = (time_taken / total_time * 100) if total_time > 0 else 0
        report_lines.append(f"  {stage.replace('_', ' ').title()}: {time_taken:.2f}s ({percentage:.1f}%)")
    report_lines.append("")

    # 推理性能
    report_lines.append("INFERENCE PERFORMANCE:")
    report_lines.append(f"  Total inference time: {inference_stats['total_inference_time']:.2f}s")
    report_lines.append(
        f"  Average inference time per image: {inference_stats['avg_inference_time_per_image'] * 1000:.1f}ms")
    report_lines.append(f"  Pure inference throughput: {inference_stats['images_per_second']:.2f} images/second")

    if inference_stats['batch_times']:
        report_lines.append(f"  Fastest batch: {min(inference_stats['batch_times']) * 1000:.1f}ms")
        report_lines.append(f"  Slowest batch: {max(inference_stats['batch_times']) * 1000:.1f}ms")
        report_lines.append(f"  Standard deviation: {np.std(inference_stats['batch_times']) * 1000:.1f}ms")
    report_lines.append("")

    # 内存使用
    report_lines.append("MEMORY USAGE:")
    report_lines.append("  CPU Memory:")
    report_lines.append(f"    Initial RSS: {memory_stats['initial_memory']['rss_mb']:.1f} MB")
    report_lines.append(f"    Final RSS: {memory_stats['final_memory']['rss_mb']:.1f} MB")
    report_lines.append(
        f"    Memory increase: {memory_stats['final_memory']['rss_mb'] - memory_stats['initial_memory']['rss_mb']:.1f} MB")

    if memory_stats['initial_gpu_memory'] and memory_stats['final_gpu_memory']:
        report_lines.append("  GPU Memory:")
        report_lines.append(f"    Initial allocated: {memory_stats['initial_gpu_memory']['allocated_mb']:.1f} MB")
        report_lines.append(f"    Final allocated: {memory_stats['final_gpu_memory']['allocated_mb']:.1f} MB")
        report_lines.append(
            f"    GPU memory increase: {memory_stats['final_gpu_memory']['allocated_mb'] - memory_stats['initial_gpu_memory']['allocated_mb']:.1f} MB")
    report_lines.append("")

    # 性能评估
    report_lines.append("PERFORMANCE ASSESSMENT:")
    # 针对U-Net模型设置更宽松的性能标准，因为U-Net通常比简单CNN慢
    if inference_stats['images_per_second'] > 30:
        report_lines.append(safe_text("  ✓ Excellent performance (>30 img/sec)"))
    elif inference_stats['images_per_second'] > 15:
        report_lines.append(safe_text("  ○ Good performance (15-30 img/sec)"))
    elif inference_stats['images_per_second'] > 8:
        report_lines.append(safe_text("  △ Acceptable performance (8-15 img/sec)"))
    else:
        report_lines.append(safe_text("  ⚠ Low performance (<8 img/sec) - typical for U-Net architecture"))

    report_lines.append("")

    # U-Net特定优化建议
    report_lines.append("U-NET SPECIFIC OPTIMIZATIONS:")
    report_lines.append("  • Consider reducing base_channels for faster inference")
    report_lines.append("  • Try using smaller input image size")
    report_lines.append("  • Use depth-wise separable convolutions")
    report_lines.append("  • Implement model pruning and quantization")

    report_lines.append("=" * 60)

    # 保存报告到文件
    report_content = "\n".join(report_lines)
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        print(f"Detailed efficiency report saved to: {output_path}")
    except UnicodeEncodeError as e:
        # 如果UTF-8也失败，使用ASCII安全版本
        safe_report_content = safe_text(report_content)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(safe_report_content)
        print(f"Efficiency report saved with ASCII-safe characters to: {output_path}")

    # 同时在控制台输出（使用安全文本）
    safe_console_content = safe_text(report_content)
    print("\n" + safe_console_content)


def predict_images():
    # 记录开始时间和内存使用
    total_start_time = time.time()
    initial_memory = get_memory_usage()
    initial_gpu_memory = get_gpu_memory_usage()

    print("Starting U-Net smoke concentration prediction...")
    print(f"Using device: {DEVICE}")

    # 检查模型文件是否存在
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"模型文件不存在: {MODEL_PATH}")

    # 检查图像文件夹是否存在
    if not os.path.exists(IMAGE_FOLDER):
        raise FileNotFoundError(f"图像文件夹不存在: {IMAGE_FOLDER}")

    # 创建输出目录
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # 加载模型 - 计时
    model_loading_start = time.time()
    print("加载模型...")
    model = UNetConcentrationEstimator(in_channels=3, base_channels=64, dropout=0.3).to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model_loading_time = time.time() - model_loading_start

    # 创建数据集和数据加载器 - 计时
    dataset_creation_start = time.time()
    dataset = PredictionDataset(IMAGE_FOLDER, transform=transform)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)  # 减小批大小以适应U-Net内存需求
    dataset_creation_time = time.time() - dataset_creation_start

    total_images = len(dataset)
    print(f"开始预测 {total_images} 张图像...")

    # 进行预测
    results = []

    # 初始化计时变量
    total_inference_time = 0
    batch_times = []
    data_loading_times = []

    with torch.no_grad():
        for batch_idx, (batch_imgs, batch_names) in enumerate(dataloader):
            # 数据加载计时
            data_loading_start = time.time()
            batch_imgs = batch_imgs.to(DEVICE)
            data_loading_time = time.time() - data_loading_start
            data_loading_times.append(data_loading_time)

            # 模型推理计时
            inference_start = time.time()
            predictions = model(batch_imgs)
            inference_time = time.time() - inference_start

            total_inference_time += inference_time
            batch_times.append(inference_time)

            # 转换预测值
            if USE_LOG_LABEL:
                predictions_orig = torch.expm1(predictions.cpu())
            else:
                predictions_orig = predictions.cpu()

            # 收集结果
            for i, img_name in enumerate(batch_names):
                concentration = predictions_orig[i].item()
                results.append({
                    'filename': img_name,
                    'predicted_concentration': concentration
                })

            # 进度显示
            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(dataloader):
                elapsed = time.time() - total_start_time
                images_processed = (batch_idx + 1) * dataloader.batch_size
                if images_processed > total_images:
                    images_processed = total_images

                images_per_sec = images_processed / elapsed
                remaining_images = total_images - images_processed
                remaining_time = remaining_images / images_per_sec if images_per_sec > 0 else 0

                print(f"Processed {images_processed}/{total_images} images - "
                      f"{images_per_sec:.2f} img/sec - "
                      f"ETA: {remaining_time:.1f}s")

    # 计算总时间和效率指标
    total_end_time = time.time()
    total_time = total_end_time - total_start_time

    # 内存使用统计
    final_memory = get_memory_usage()
    final_gpu_memory = get_gpu_memory_usage()

    # 计算各种时间指标
    avg_inference_time_per_image = total_inference_time / total_images
    images_per_second = total_images / total_inference_time if total_inference_time > 0 else 0
    total_images_per_second = total_images / total_time

    # 时间分布
    time_breakdown = {
        'model_loading': model_loading_time,
        'dataset_creation': dataset_creation_time,
        'data_loading': sum(data_loading_times),
        'inference': total_inference_time,
        'other': total_time - (
                    model_loading_time + dataset_creation_time + sum(data_loading_times) + total_inference_time)
    }

    # 保存结果到CSV
    df_results = pd.DataFrame(results)
    df_results.to_csv(OUTPUT_CSV, index=False)

    print(f"预测完成！结果已保存到: {OUTPUT_CSV}")
    print(f"共处理 {len(results)} 张图像")

    # 显示一些统计信息
    if len(results) > 0:
        print(f"\n预测浓度统计:")
        print(f"  最小值: {df_results['predicted_concentration'].min():.4f}")
        print(f"  最大值: {df_results['predicted_concentration'].max():.4f}")
        print(f"  平均值: {df_results['predicted_concentration'].mean():.4f}")
        print(f"  中位数: {df_results['predicted_concentration'].median():.4f}")
        print(f"  标准差: {df_results['predicted_concentration'].std():.4f}")

        # 显示前几个预测结果
        print(f"\n前5个预测结果:")
        for i, row in df_results.head().iterrows():
            print(f"  {row['filename']}: {row['predicted_concentration']:.4f}")

    # 生成效率报告
    generate_efficiency_report(
        total_images=total_images,
        total_time=total_time,
        time_breakdown=time_breakdown,
        inference_stats={
            'total_inference_time': total_inference_time,
            'avg_inference_time_per_image': avg_inference_time_per_image,
            'images_per_second': images_per_second,
            'total_images_per_second': total_images_per_second,
            'batch_times': batch_times
        },
        memory_stats={
            'initial_memory': initial_memory,
            'final_memory': final_memory,
            'initial_gpu_memory': initial_gpu_memory,
            'final_gpu_memory': final_gpu_memory
        },
        device=DEVICE,
        output_path=EFFICIENCY_REPORT
    )

    return df_results, {
        'total_time': total_time,
        'images_per_second': images_per_second,
        'total_images': total_images
    }


if __name__ == "__main__":
    try:
        results, efficiency_info = predict_images()

        # 打印简要结果
        print(f"\nPrediction completed!")
        print(f"Total images: {efficiency_info['total_images']}")
        print(f"Total time: {efficiency_info['total_time']:.2f}s")
        print(f"Throughput: {efficiency_info['images_per_second']:.2f} images/second")

    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback

        traceback.print_exc()