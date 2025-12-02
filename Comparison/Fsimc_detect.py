import os
import math
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import csv
import glob
import time
import psutil
import gc
from scipy import ndimage

# -------------- CONFIG --------------
DATA_CSV = "../data/sample_test/label.csv"
IMAGE_ROOT = ""
IMG_SIZE = 320
DEVICE = "cpu"  # 传统方法不需要GPU
RESULTS_DIR = "../results/fsimc_regression"
os.makedirs(RESULTS_DIR, exist_ok=True)

# 回归模型选择
REGRESSION_MODEL = "ridge"  # 可选: "linear", "ridge", "random_forest"

# 预测配置
PREDICTION_MODE = True  # 设置为True以启用预测模式
PREDICTION_IMAGE_DIR = "../data/Camera2/output_frames1"  # 待预测图像文件夹
PREDICTION_BASELINE_IMAGE = "../data/Camera2/10_46_18.jpg"  # 基准图像路径
PREDICTION_OUTPUT_CSV = "../results/detect/FSIMc_prediction_results.csv"  # 预测结果输出路径
EFFICIENCY_REPORT = "../results/detect/FSIMc_efficiency_report.txt"  # 效率报告路径

# Matplotlib global aesthetics
plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14
})
FIG_DPI = 200


# -------------- 效率监控函数 --------------
def get_memory_usage():
    """获取当前内存使用情况"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    return {
        'rss_mb': memory_info.rss / 1024 / 1024,  # 物理内存
        'vms_mb': memory_info.vms / 1024 / 1024,  # 虚拟内存
    }


def start_timer():
    """开始计时器"""
    return time.time()


def end_timer(start_time, operation_name=""):
    """结束计时器并返回耗时"""
    elapsed = time.time() - start_time
    if operation_name:
        print(f"{operation_name} 耗时: {elapsed:.2f}秒")
    return elapsed


# -------------- FSIMc 计算函数 --------------
def calculate_fsimc(img1, img2):
    """
    计算两幅彩色图像之间的FSIMc指数
    基于: https://www4.comp.polyu.edu.hk/~cslzhang/IQA/FSIM/FSIM.htm
    """
    # 将图像转换为numpy数组
    img1 = np.array(img1).astype(np.float32)
    img2 = np.array(img2).astype(np.float32)

    # 确保图像大小一致
    if img1.shape != img2.shape:
        img2 = np.array(Image.fromarray(img2.astype(np.uint8)).resize((img1.shape[1], img1.shape[0])))

    # 转换为YCbCr颜色空间
    def rgb2ycbcr(rgb):
        # 转换矩阵
        transform = np.array([[0.299, 0.587, 0.114],
                              [-0.1687, -0.3313, 0.5],
                              [0.5, -0.4187, -0.0813]])
        ycbcr = np.dot(rgb.reshape(-1, 3), transform.T)
        ycbcr[:, 1:] += 128
        return ycbcr.reshape(rgb.shape)

    ycbcr1 = rgb2ycbcr(img1)
    ycbcr2 = rgb2ycbcr(img2)

    # 提取Y通道（亮度）
    Y1 = ycbcr1[:, :, 0]
    Y2 = ycbcr2[:, :, 0]

    # 计算相位一致性（简化版本）
    def phase_congruency(img):
        """简化的相位一致性计算"""
        # 使用Sobel算子计算梯度
        dx = ndimage.sobel(img, axis=1)
        dy = ndimage.sobel(img, axis=0)

        # 梯度幅度
        magnitude = np.sqrt(dx ** 2 + dy ** 2)

        # 简化的相位一致性度量
        pc = magnitude / (np.sqrt(np.mean(magnitude ** 2)) + 1e-8)
        return np.clip(pc, 0, 1)

    PC1 = phase_congruency(Y1)
    PC2 = phase_congruency(Y2)

    # 计算梯度幅度（作为特征相似度的替代）
    def gradient_magnitude(img):
        dx = ndimage.sobel(img, axis=1)
        dy = ndimage.sobel(img, axis=0)
        return np.sqrt(dx ** 2 + dy ** 2)

    GM1 = gradient_magnitude(Y1)
    GM2 = gradient_magnitude(Y2)

    # 计算相似度图
    T1 = 0.85  # PC的阈值
    T2 = 160  # GM的阈值

    # PC相似度
    PC_max = np.maximum(PC1, PC2)
    S_pc = (2 * PC1 * PC2 + T1) / (PC1 ** 2 + PC2 ** 2 + T1)

    # GM相似度
    S_gm = (2 * GM1 * GM2 + T2) / (GM1 ** 2 + GM2 ** 2 + T2)

    # 结合相似度
    S_l = S_pc * S_gm

    # 计算FSIM
    PCm = np.maximum(PC1, PC2)
    numerator = np.sum(S_l * PCm)
    denominator = np.sum(PCm)

    if denominator == 0:
        return 0.0

    FSIM = numerator / denominator

    # 颜色相似度（简化）
    def color_similarity(img1, img2):
        # 计算颜色直方图相似度
        hist1 = np.histogram(img1.reshape(-1, 3), bins=8, range=(0, 255))[0]
        hist2 = np.histogram(img2.reshape(-1, 3), bins=8, range=(0, 255))[0]

        # 归一化
        hist1 = hist1 / (np.sum(hist1) + 1e-8)
        hist2 = hist2 / (np.sum(hist2) + 1e-8)

        # Bhattacharyya系数
        bc = np.sum(np.sqrt(hist1 * hist2))
        return bc

    S_c = color_similarity(img1, img2)

    # FSIMc = FSIM * S_c^λ，λ=0.03
    FSIMc = FSIM * (S_c ** 0.03)

    return FSIMc


def extract_fsimc_features(baseline_path, smoke_path):
    """
    从图像对中提取FSIMc相关特征
    """
    baseline_img = Image.open(baseline_path).convert("RGB")
    smoke_img = Image.open(smoke_path).convert("RGB")

    # 调整图像大小
    baseline_img = baseline_img.resize((IMG_SIZE, IMG_SIZE))
    smoke_img = smoke_img.resize((IMG_SIZE, IMG_SIZE))

    # 计算全局FSIMc
    global_fsimc = calculate_fsimc(baseline_img, smoke_img)

    # 计算分块FSIMc特征（将图像分为4x4块）
    block_size = IMG_SIZE // 4
    block_features = []

    for i in range(4):
        for j in range(4):
            baseline_block = baseline_img.crop((j * block_size, i * block_size,
                                                (j + 1) * block_size, (i + 1) * block_size))
            smoke_block = smoke_img.crop((j * block_size, i * block_size,
                                          (j + 1) * block_size, (i + 1) * block_size))

            block_fsimc = calculate_fsimc(baseline_block, smoke_block)
            block_features.append(block_fsimc)

    # 计算统计特征
    block_features = np.array(block_features)
    stats_features = [
        np.mean(block_features),  # 均值
        np.std(block_features),  # 标准差
        np.min(block_features),  # 最小值
        np.max(block_features),  # 最大值
        np.median(block_features),  # 中位数
    ]

    # 组合所有特征
    all_features = [global_fsimc] + block_features.tolist() + stats_features

    return all_features


# -------------- 数据准备 --------------
def prepare_features(df):
    """
    为所有样本准备FSIMc特征
    """
    features_list = []
    concentration_list = []

    # 效率监控
    feature_extraction_times = []
    initial_memory = get_memory_usage()

    print("正在提取FSIMc特征...")
    for idx, row in df.iterrows():
        try:
            start_time = time.time()

            baseline_path = os.path.join(IMAGE_ROOT, row['baseline_img'])
            smoke_path = os.path.join(IMAGE_ROOT, row['smoke_img'])

            features = extract_fsimc_features(baseline_path, smoke_path)
            features_list.append(features)
            concentration_list.append(row['concentration'])

            # 记录时间
            extraction_time = time.time() - start_time
            feature_extraction_times.append(extraction_time)

            if idx % 100 == 0:
                avg_time = np.mean(feature_extraction_times)
                remaining = (len(df) - idx - 1) * avg_time
                print(f"已处理 {idx}/{len(df)} 个样本 - 平均时间: {avg_time:.2f}s - 预计剩余: {remaining:.1f}s")

        except Exception as e:
            print(f"处理样本 {idx} 时出错: {e}")
            continue

    X = np.array(features_list)
    y = np.array(concentration_list)

    # 特征提取效率统计
    final_memory = get_memory_usage()
    efficiency_stats = {
        'total_samples': len(features_list),
        'total_time': sum(feature_extraction_times),
        'avg_time_per_sample': np.mean(feature_extraction_times),
        'std_time_per_sample': np.std(feature_extraction_times),
        'min_time': np.min(feature_extraction_times),
        'max_time': np.max(feature_extraction_times),
        'samples_per_second': len(features_list) / sum(feature_extraction_times) if sum(
            feature_extraction_times) > 0 else 0,
        'memory_used_mb': final_memory['rss_mb'] - initial_memory['rss_mb'],
        'feature_dimension': X.shape[1]
    }

    print(f"特征提取完成。特征维度: {X.shape}")
    print(f"特征提取效率: {efficiency_stats['samples_per_second']:.2f} 样本/秒")

    return X, y, efficiency_stats


# -------------- 模型训练和评估 --------------
def train_and_evaluate_model(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    训练和评估回归模型
    """
    # 选择回归模型
    if REGRESSION_MODEL == "linear":
        model = LinearRegression()
    elif REGRESSION_MODEL == "ridge":
        model = Ridge(alpha=1.0)
    elif REGRESSION_MODEL == "random_forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"不支持的回归模型: {REGRESSION_MODEL}")

    # 创建管道（标准化 + 回归）
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', model)
    ])

    # 训练模型
    print(f"训练 {REGRESSION_MODEL} 回归模型...")
    training_start = time.time()
    pipeline.fit(X_train, y_train)
    training_time = time.time() - training_start

    # 预测
    prediction_start = time.time()
    y_train_pred = pipeline.predict(X_train)
    y_val_pred = pipeline.predict(X_val)
    y_test_pred = pipeline.predict(X_test)
    prediction_time = time.time() - prediction_start

    # 计算指标
    def calculate_metrics(y_true, y_pred):
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        return rmse, mae, r2

    train_rmse, train_mae, train_r2 = calculate_metrics(y_train, y_train_pred)
    val_rmse, val_mae, val_r2 = calculate_metrics(y_val, y_val_pred)
    test_rmse, test_mae, test_r2 = calculate_metrics(y_test, y_test_pred)

    print(f"训练集 - RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}")
    print(f"验证集 - RMSE: {val_rmse:.4f}, MAE: {val_mae:.4f}, R²: {val_r2:.4f}")
    print(f"测试集 - RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")

    # 训练效率统计
    training_efficiency = {
        'training_time': training_time,
        'prediction_time': prediction_time,
        'avg_prediction_time_per_sample': prediction_time / (len(X_train) + len(X_val) + len(X_test)),
        'train_metrics': (train_rmse, train_mae, train_r2),
        'val_metrics': (val_rmse, val_mae, val_r2),
        'test_metrics': (test_rmse, test_mae, test_r2)
    }

    return pipeline, y_test_pred, training_efficiency


# -------------- 预测函数 --------------
def predict_images(model, baseline_image_path, image_dir, output_csv):
    """
    对文件夹中的图像进行浓度预测
    """
    # 获取所有图像文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []

    for extension in image_extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, extension)))
        image_paths.extend(glob.glob(os.path.join(image_dir, extension.upper())))

    if not image_paths:
        print(f"在 {image_dir} 中没有找到图像文件")
        return None

    print(f"找到 {len(image_paths)} 个图像文件进行预测")

    # 预测结果列表
    predictions = []
    prediction_times = []
    feature_extraction_times = []

    total_start = time.time()

    for i, image_path in enumerate(image_paths):
        try:
            # 特征提取计时
            feature_start = time.time()
            features = extract_fsimc_features(baseline_image_path, image_path)
            feature_time = time.time() - feature_start
            feature_extraction_times.append(feature_time)

            features_array = np.array(features).reshape(1, -1)

            # 预测计时
            prediction_start = time.time()
            concentration = model.predict(features_array)[0]
            prediction_time = time.time() - prediction_start
            prediction_times.append(prediction_time)

            # 获取文件名
            filename = os.path.basename(image_path)

            predictions.append({
                'filename': filename,
                'predicted_concentration': concentration
            })

            # 进度显示
            if (i + 1) % 10 == 0 or (i + 1) == len(image_paths):
                elapsed = time.time() - total_start
                avg_time = elapsed / (i + 1)
                remaining = (len(image_paths) - i - 1) * avg_time
                print(f"预测进度: {i + 1}/{len(image_paths)} - "
                      f"平均时间: {avg_time:.2f}s - 预计剩余: {remaining:.1f}s")

        except Exception as e:
            print(f"预测图像 {image_path} 时出错: {e}")
            continue

    total_time = time.time() - total_start

    # 预测效率统计
    prediction_efficiency = {
        'total_images': len(predictions),
        'total_time': total_time,
        'avg_feature_extraction_time': np.mean(feature_extraction_times) if feature_extraction_times else 0,
        'avg_prediction_time': np.mean(prediction_times) if prediction_times else 0,
        'images_per_second': len(predictions) / total_time if total_time > 0 else 0,
        'feature_extraction_ratio': np.mean(feature_extraction_times) / (np.mean(feature_extraction_times) + np.mean(
            prediction_times)) if feature_extraction_times and prediction_times else 0
    }

    # 保存结果到CSV
    if predictions:
        df_results = pd.DataFrame(predictions)
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df_results.to_csv(output_csv, index=False)
        print(f"预测结果已保存到: {output_csv}")

        return prediction_efficiency
    else:
        print("没有成功预测任何图像")
        return None


# -------------- 效率报告生成 --------------
def generate_efficiency_report(feature_stats, training_stats, prediction_stats, overall_time):
    """生成详细的效率报告"""

    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("FSIMc 回归方法效率报告")
    report_lines.append("=" * 60)
    report_lines.append(f"时间戳: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"回归模型: {REGRESSION_MODEL}")
    report_lines.append(f"图像尺寸: {IMG_SIZE}x{IMG_SIZE}")
    report_lines.append("")

    # 总体统计
    report_lines.append("总体统计:")
    report_lines.append(f"  总运行时间: {overall_time:.2f} 秒")
    report_lines.append("")

    # 特征提取效率
    if feature_stats:
        report_lines.append("特征提取效率:")
        report_lines.append(f"  总样本数: {feature_stats['total_samples']}")
        report_lines.append(f"  总特征提取时间: {feature_stats['total_time']:.2f} 秒")
        report_lines.append(f"  平均每样本特征提取时间: {feature_stats['avg_time_per_sample'] * 1000:.1f} 毫秒")
        report_lines.append(f"  特征提取速度: {feature_stats['samples_per_second']:.2f} 样本/秒")
        report_lines.append(f"  最快特征提取: {feature_stats['min_time'] * 1000:.1f} 毫秒")
        report_lines.append(f"  最慢特征提取: {feature_stats['max_time'] * 1000:.1f} 毫秒")
        report_lines.append(f"  时间标准差: {feature_stats['std_time_per_sample'] * 1000:.1f} 毫秒")
        report_lines.append(f"  特征维度: {feature_stats['feature_dimension']}")
        report_lines.append(f"  内存使用: {feature_stats['memory_used_mb']:.1f} MB")
        report_lines.append("")

    # 训练效率
    if training_stats:
        report_lines.append("模型训练效率:")
        report_lines.append(f"  训练时间: {training_stats['training_time']:.2f} 秒")
        report_lines.append(f"  预测时间: {training_stats['prediction_time']:.2f} 秒")
        report_lines.append(f"  平均每样本预测时间: {training_stats['avg_prediction_time_per_sample'] * 1000:.1f} 毫秒")
        report_lines.append("")

        # 模型性能
        report_lines.append("模型性能:")
        train_rmse, train_mae, train_r2 = training_stats['train_metrics']
        val_rmse, val_mae, val_r2 = training_stats['val_metrics']
        test_rmse, test_mae, test_r2 = training_stats['test_metrics']

        report_lines.append("  训练集:")
        report_lines.append(f"    RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}")
        report_lines.append("  验证集:")
        report_lines.append(f"    RMSE: {val_rmse:.4f}, MAE: {val_mae:.4f}, R²: {val_r2:.4f}")
        report_lines.append("  测试集:")
        report_lines.append(f"    RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")
        report_lines.append("")

    # 预测效率
    if prediction_stats:
        report_lines.append("批量预测效率:")
        report_lines.append(f"  预测图像数量: {prediction_stats['total_images']}")
        report_lines.append(f"  总预测时间: {prediction_stats['total_time']:.2f} 秒")
        report_lines.append(f"  平均特征提取时间: {prediction_stats['avg_feature_extraction_time'] * 1000:.1f} 毫秒")
        report_lines.append(f"  平均模型预测时间: {prediction_stats['avg_prediction_time'] * 1000:.1f} 毫秒")
        report_lines.append(f"  总体预测速度: {prediction_stats['images_per_second']:.2f} 图像/秒")
        report_lines.append(f"  特征提取时间占比: {prediction_stats['feature_extraction_ratio'] * 100:.1f}%")
        report_lines.append("")

    # 性能评估
    report_lines.append("性能评估:")
    if prediction_stats and prediction_stats['images_per_second'] > 5:
        report_lines.append("  ✓ 优秀性能 (>5 图像/秒)")
    elif prediction_stats and prediction_stats['images_per_second'] > 2:
        report_lines.append("  ○ 良好性能 (2-5 图像/秒)")
    elif prediction_stats and prediction_stats['images_per_second'] > 1:
        report_lines.append("  △ 可接受性能 (1-2 图像/秒)")
    else:
        report_lines.append("  ⚠ 较低性能 (<1 图像/秒) - 考虑优化")

    # 优化建议
    report_lines.append("")
    report_lines.append("优化建议:")
    if feature_stats and feature_stats['avg_time_per_sample'] > 1.0:
        report_lines.append("  • 特征提取耗时较长，考虑简化FSIMc计算")
    if prediction_stats and prediction_stats['feature_extraction_ratio'] > 0.8:
        report_lines.append("  • 特征提取是主要瓶颈，考虑并行处理")
    if training_stats and training_stats['training_time'] > 60:
        report_lines.append("  • 训练时间较长，考虑使用更简单的模型")

    report_lines.append("=" * 60)

    # 保存报告
    report_content = "\n".join(report_lines)
    with open(EFFICIENCY_REPORT, 'w', encoding='utf-8') as f:
        f.write(report_content)

    # 控制台输出
    print("\n" + report_content)
    print(f"详细效率报告已保存到: {EFFICIENCY_REPORT}")


# -------------- 可视化函数 --------------
def plot_true_vs_pred(y_true, y_pred, title_suffix="", filename="true_vs_pred.png"):
    fig, ax = plt.subplots(figsize=(8, 8))

    # 散点图
    ax.scatter(y_true, y_pred, alpha=0.6, s=50)

    # 理想线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线')

    # 回归线
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    ax.plot(y_true, p(y_true), 'g-', linewidth=2, label='回归线')

    ax.set_xlabel('真实浓度')
    ax.set_ylabel('预测浓度')
    ax.set_title(f'真实值 vs 预测值 {title_suffix}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 添加R²文本
    r2 = r2_score(y_true, y_pred)
    ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes,
            fontsize=14, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=FIG_DPI, bbox_inches='tight')
    plt.close()
    print(f"保存图像: {filename}")


def plot_residuals(y_true, y_pred, title_suffix="", filename="residuals.png"):
    residuals = y_pred - y_true

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 残差散点图
    ax1.scatter(y_pred, residuals, alpha=0.6)
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_xlabel('预测浓度')
    ax1.set_ylabel('残差')
    ax1.set_title(f'残差图 {title_suffix}')
    ax1.grid(True, alpha=0.3)

    # 残差直方图
    ax2.hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    ax2.axvline(x=0, color='r', linestyle='--')
    ax2.set_xlabel('残差')
    ax2.set_ylabel('频数')
    ax2.set_title(f'残差分布 {title_suffix}')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=FIG_DPI, bbox_inches='tight')
    plt.close()
    print(f"保存图像: {filename}")


def plot_feature_importance(pipeline, feature_names, filename="feature_importance.png"):
    """绘制特征重要性（对于支持特征重要性的模型）"""
    if hasattr(pipeline.named_steps['regressor'], 'coef_'):
        # 线性模型系数
        importance = pipeline.named_steps['regressor'].coef_
    elif hasattr(pipeline.named_steps['regressor'], 'feature_importances_'):
        # 树模型特征重要性
        importance = pipeline.named_steps['regressor'].feature_importances_
    else:
        print("该模型不支持特征重要性分析")
        return

    # 取绝对值并排序
    idx = np.argsort(np.abs(importance))[::-1]
    importance = importance[idx]
    feature_names = [feature_names[i] for i in idx]

    # 只显示前20个最重要的特征
    n_top = min(20, len(importance))

    fig, ax = plt.subplots(figsize=(12, 8))
    y_pos = np.arange(n_top)
    ax.barh(y_pos, importance[:n_top][::-1])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names[:n_top][::-1])
    ax.set_xlabel('特征重要性')
    ax.set_title('特征重要性排序')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=FIG_DPI, bbox_inches='tight')
    plt.close()
    print(f"保存图像: {filename}")


# -------------- 主函数 --------------
def main():
    # 记录总开始时间
    total_start_time = time.time()
    initial_memory = get_memory_usage()

    print("FSIMc回归方法开始执行...")
    print(f"初始内存使用: {initial_memory['rss_mb']:.1f} MB")

    # 加载数据
    df = pd.read_csv(DATA_CSV)
    required_cols = {'baseline_img', 'smoke_img', 'concentration'}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV必须包含列: {required_cols}. 找到: {list(df.columns)}")

    print(f"加载数据: {len(df)} 个样本")

    # 准备特征
    X, y, feature_stats = prepare_features(df)

    # 数据划分（使用分层抽样）
    n_bins = min(10, len(df) // 10)  # 动态确定分箱数
    df_temp = df.iloc[:len(X)]  # 确保长度一致
    df_temp['concentration_bin'] = pd.cut(y, bins=n_bins, labels=False)

    # 训练集 + 临时集
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, temp_idx = next(sss1.split(X, df_temp['concentration_bin']))

    X_train, X_temp = X[train_idx], X[temp_idx]
    y_train, y_temp = y[train_idx], y[temp_idx]

    # 验证集 + 测试集
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(sss2.split(X_temp, df_temp.iloc[temp_idx]['concentration_bin']))

    X_val, X_test = X_temp[val_idx], X_temp[test_idx]
    y_val, y_test = y_temp[val_idx], y_temp[test_idx]

    print(f"数据划分: 训练集 {len(X_train)}, 验证集 {len(X_val)}, 测试集 {len(X_test)}")

    # 训练和评估模型
    model, y_test_pred, training_stats = train_and_evaluate_model(X_train, y_train, X_val, y_val, X_test, y_test)

    # 可视化结果
    plot_true_vs_pred(y_test, y_test_pred, "(测试集)", "test_true_vs_pred.png")
    plot_residuals(y_test, y_test_pred, "(测试集)", "test_residuals.png")

    # 特征名称（用于特征重要性图）
    feature_names = ["global_fsimc"] + [f"block_{i}_{j}" for i in range(4) for j in range(4)] + \
                    ["mean", "std", "min", "max", "median"]
    plot_feature_importance(model, feature_names)

    # 保存结果
    results_df = pd.DataFrame({
        'true_concentration': y_test,
        'predicted_concentration': y_test_pred,
        'residual': y_test_pred - y_test
    })
    results_df.to_csv(os.path.join(RESULTS_DIR, "test_results.csv"), index=False)

    # 保存指标
    with open(os.path.join(RESULTS_DIR, "metrics.txt"), "w") as f:
        f.write("基于FSIMc的特征回归模型评估结果\n")
        f.write("=" * 50 + "\n")
        f.write(f"回归模型: {REGRESSION_MODEL}\n")
        f.write(f"特征数量: {X.shape[1]}\n\n")

        f.write("训练集指标:\n")
        f.write(f"  RMSE: {training_stats['train_metrics'][0]:.4f}\n")
        f.write(f"  MAE:  {training_stats['train_metrics'][1]:.4f}\n")
        f.write(f"  R2:   {training_stats['train_metrics'][2]:.4f}\n\n")

        f.write("验证集指标:\n")
        f.write(f"  RMSE: {training_stats['val_metrics'][0]:.4f}\n")
        f.write(f"  MAE:  {training_stats['val_metrics'][1]:.4f}\n")
        f.write(f"  R2:   {training_stats['val_metrics'][2]:.4f}\n\n")

        f.write("测试集指标:\n")
        f.write(f"  RMSE: {training_stats['test_metrics'][0]:.4f}\n")
        f.write(f"  MAE:  {training_stats['test_metrics'][1]:.4f}\n")
        f.write(f"  R2:   {training_stats['test_metrics'][2]:.4f}\n")

    print(f"\n所有结果已保存到: {RESULTS_DIR}")
    print(
        f"测试集最终结果 - RMSE: {training_stats['test_metrics'][0]:.4f}, MAE: {training_stats['test_metrics'][1]:.4f}, R²: {training_stats['test_metrics'][2]:.4f}")

    # 预测模式
    prediction_stats = None
    if PREDICTION_MODE:
        print("\n开始预测文件夹中的图像...")
        if not os.path.exists(PREDICTION_BASELINE_IMAGE):
            print(f"警告: 基准图像不存在: {PREDICTION_BASELINE_IMAGE}")
            print("请设置正确的基准图像路径")
        elif not os.path.exists(PREDICTION_IMAGE_DIR):
            print(f"警告: 预测图像文件夹不存在: {PREDICTION_IMAGE_DIR}")
            print("请设置正确的预测图像文件夹路径")
        else:
            prediction_stats = predict_images(model, PREDICTION_BASELINE_IMAGE, PREDICTION_IMAGE_DIR,
                                              PREDICTION_OUTPUT_CSV)

    # 计算总时间
    total_time = time.time() - total_start_time
    final_memory = get_memory_usage()

    print(f"\n总执行时间: {total_time:.2f} 秒")
    print(f"最终内存使用: {final_memory['rss_mb']:.1f} MB")
    print(f"内存增长: {final_memory['rss_mb'] - initial_memory['rss_mb']:.1f} MB")

    # 生成效率报告
    generate_efficiency_report(feature_stats, training_stats, prediction_stats, total_time)


if __name__ == "__main__":
    main()