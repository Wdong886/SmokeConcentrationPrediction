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
MODEL_PATH = "../results/dccnn_smoke_concentration/best_dccnn_model.pth"  # 训练好的模型路径
IMAGE_FOLDER = "../data/Camera2/output_frames1"  # 待预测图像的文件夹路径
OUTPUT_CSV = "../results/predictions_CNN.csv"  # 输出CSV文件路径（修改为CSV）
EFFICIENCY_REPORT = "../results/CNN_efficiency_report.txt"  # 效率报告路径
IMG_SIZE = 40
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

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_folder, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, img_name


# 加载模型（需要重新定义模型结构）
class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_attention(x)
        x = x * ca
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(spatial_input)
        x = x * sa
        return x


class SubChannel1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.cbam3 = CBAM(64)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU(inplace=True)
        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.relu5 = nn.ReLU(inplace=True)
        self.cbam5 = CBAM(128)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv6 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.relu6 = nn.ReLU(inplace=True)
        self.conv7 = nn.Conv2d(256, 384, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(384)
        self.relu7 = nn.ReLU(inplace=True)
        self.cbam7 = CBAM(384)
        self.conv8 = nn.Conv2d(384, 384, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(384)
        self.relu8 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.cbam3(x)
        x = self.pool1(x)
        x = self.relu4(self.bn4(self.conv4(x)))
        x = self.relu5(self.bn5(self.conv5(x)))
        x = self.cbam5(x)
        x = self.pool2(x)
        x = self.relu6(self.bn6(self.conv6(x)))
        x = self.relu7(self.bn7(self.conv7(x)))
        x = self.cbam7(x)
        x = self.relu8(self.bn8(self.conv8(x)))
        x = self.pool3(x)
        return x


class SubChannel2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=7, padding=3)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU(inplace=True)
        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.relu5 = nn.ReLU(inplace=True)
        self.conv6 = nn.Conv2d(32 + 128, 128, kernel_size=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.relu6 = nn.ReLU(inplace=True)
        self.cbam6 = CBAM(128)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv7 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(256)
        self.relu7 = nn.ReLU(inplace=True)
        self.conv8 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(256)
        self.relu8 = nn.ReLU(inplace=True)
        self.cbam8 = CBAM(256)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv9 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn9 = nn.BatchNorm2d(512)
        self.relu9 = nn.ReLU(inplace=True)
        self.conv10 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn10 = nn.BatchNorm2d(512)
        self.relu10 = nn.ReLU(inplace=True)
        self.cbam10 = CBAM(512)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv11 = nn.Conv2d(512, 512, kernel_size=1)
        self.bn11 = nn.BatchNorm2d(512)
        self.relu11 = nn.ReLU(inplace=True)
        self.conv12 = nn.Conv2d(512, 1, kernel_size=1)
        self.relu12 = nn.ReLU(inplace=True)

    def forward(self, x):
        conv1_out = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(conv1_out))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.relu4(self.bn4(self.conv4(x)))
        x = self.relu5(self.bn5(self.conv5(x)))
        conv1_resized = nn.functional.interpolate(conv1_out, size=x.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([conv1_resized, x], dim=1)
        x = self.relu6(self.bn6(self.conv6(x)))
        x = self.cbam6(x)
        x = self.pool1(x)
        x = self.relu7(self.bn7(self.conv7(x)))
        x = self.relu8(self.bn8(self.conv8(x)))
        x = self.cbam8(x)
        x = self.pool2(x)
        x = self.relu9(self.bn9(self.conv9(x)))
        x = self.relu10(self.bn10(self.conv10(x)))
        x = self.cbam10(x)
        x = self.pool3(x)
        x = self.relu11(self.bn11(self.conv11(x)))
        x = self.relu12(self.conv12(x))
        return x


class DCCNN(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.subchannel1 = SubChannel1()
        self.subchannel2 = SubChannel2()
        self.fusion_conv = nn.Conv2d(384 + 1, 256, kernel_size=1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.regressor = nn.Sequential(
            nn.Linear(256, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2048, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2048, 1)
        )

    def forward(self, x):
        feat1 = self.subchannel1(x)
        feat2 = self.subchannel2(x)
        if feat1.shape[2:] != feat2.shape[2:]:
            feat2 = nn.functional.interpolate(feat2, size=feat1.shape[2:], mode='bilinear', align_corners=False)
        fused_feat = torch.cat([feat1, feat2], dim=1)
        fused_feat = self.fusion_conv(fused_feat)
        global_feat = self.global_pool(fused_feat)
        global_feat = global_feat.view(global_feat.size(0), -1)
        concentration = self.regressor(global_feat)
        return concentration


def generate_efficiency_report(total_images, total_time, time_breakdown, inference_stats, memory_stats, device,
                               output_path):
    """生成详细的效率报告"""

    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("DCCNN SMOKE CONCENTRATION PREDICTION EFFICIENCY REPORT")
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
    if inference_stats['images_per_second'] > 50:
        report_lines.append(safe_text("  ✓ Excellent performance (>50 img/sec)"))
    elif inference_stats['images_per_second'] > 20:
        report_lines.append(safe_text("  ○ Good performance (20-50 img/sec)"))
    elif inference_stats['images_per_second'] > 10:
        report_lines.append(safe_text("  △ Acceptable performance (10-20 img/sec)"))
    else:
        report_lines.append(safe_text("  ⚠ Low performance (<10 img/sec) - consider optimization"))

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

    print("Starting DCCNN smoke concentration prediction...")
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
    model = DCCNN(dropout=0.5).to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model_loading_time = time.time() - model_loading_start

    # 创建数据集和数据加载器 - 计时
    dataset_creation_start = time.time()
    dataset = PredictionDataset(IMAGE_FOLDER, transform=transform)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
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
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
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