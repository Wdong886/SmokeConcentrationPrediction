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

# -------------- CONFIG --------------
DATA_CSV = "../data/sample_test/label.csv"
IMAGE_ROOT = ""
IMG_SIZE = 320
DEVICE = "cpu"  # 传统方法不需要GPU
RESULTS_DIR = "../results/fsimc_regression"
os.makedirs(RESULTS_DIR, exist_ok=True)

# 回归模型选择
REGRESSION_MODEL = "ridge"  # 可选: "linear", "ridge", "random_forest"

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
        from scipy import ndimage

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
        from scipy import ndimage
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

    print("正在提取FSIMc特征...")
    for idx, row in df.iterrows():
        try:
            baseline_path = os.path.join(IMAGE_ROOT, row['baseline_img'])
            smoke_path = os.path.join(IMAGE_ROOT, row['smoke_img'])

            features = extract_fsimc_features(baseline_path, smoke_path)
            features_list.append(features)
            concentration_list.append(row['concentration'])

            if idx % 100 == 0:
                print(f"已处理 {idx}/{len(df)} 个样本")

        except Exception as e:
            print(f"处理样本 {idx} 时出错: {e}")
            continue

    X = np.array(features_list)
    y = np.array(concentration_list)

    print(f"特征提取完成。特征维度: {X.shape}")
    return X, y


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
    pipeline.fit(X_train, y_train)

    # 预测
    y_train_pred = pipeline.predict(X_train)
    y_val_pred = pipeline.predict(X_val)
    y_test_pred = pipeline.predict(X_test)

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

    return pipeline, y_test_pred, {
        'train': (train_rmse, train_mae, train_r2),
        'val': (val_rmse, val_mae, val_r2),
        'test': (test_rmse, test_mae, test_r2)
    }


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
    # 加载数据
    df = pd.read_csv(DATA_CSV)
    required_cols = {'baseline_img', 'smoke_img', 'concentration'}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV必须包含列: {required_cols}. 找到: {list(df.columns)}")

    print(f"加载数据: {len(df)} 个样本")

    # 准备特征
    X, y = prepare_features(df)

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
    model, y_test_pred, metrics = train_and_evaluate_model(X_train, y_train, X_val, y_val, X_test, y_test)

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
        f.write(f"  RMSE: {metrics['train'][0]:.4f}\n")
        f.write(f"  MAE:  {metrics['train'][1]:.4f}\n")
        f.write(f"  R2:   {metrics['train'][2]:.4f}\n\n")

        f.write("验证集指标:\n")
        f.write(f"  RMSE: {metrics['val'][0]:.4f}\n")
        f.write(f"  MAE:  {metrics['val'][1]:.4f}\n")
        f.write(f"  R2:   {metrics['val'][2]:.4f}\n\n")

        f.write("测试集指标:\n")
        f.write(f"  RMSE: {metrics['test'][0]:.4f}\n")
        f.write(f"  MAE:  {metrics['test'][1]:.4f}\n")
        f.write(f"  R2:   {metrics['test'][2]:.4f}\n")

    print(f"\n所有结果已保存到: {RESULTS_DIR}")
    print(f"测试集最终结果 - RMSE: {metrics['test'][0]:.4f}, MAE: {metrics['test'][1]:.4f}, R²: {metrics['test'][2]:.4f}")


if __name__ == "__main__":
    main()