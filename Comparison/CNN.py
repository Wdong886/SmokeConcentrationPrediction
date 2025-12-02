import os
import math
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import matplotlib.pyplot as plt
import csv

# -------------- CONFIG --------------
DATA_CSV = "../data/sample_test/label.csv"
IMAGE_ROOT = ""
BATCH_SIZE = 2
IMG_SIZE = 40  # 根据论文改为40×40
NUM_EPOCHS = 500
LR = 1e-4
WEIGHT_DECAY = 5e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_SAVE = "compareResult/dccnn_smoke_concentration/best_dccnn_model.pth"
USE_LOG_LABEL = True
NUM_WORKERS = 4

# Early stopping patience
EARLY_STOP_PATIENCE = 30

# 学习率调度参数
WARMUP_EPOCHS = 5
MIN_LR = 1e-6

# Results folder for plots / CSV
RESULTS_DIR = "compareResult/dccnn_smoke_concentration"
os.makedirs(RESULTS_DIR, exist_ok=True)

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


# -------------- helper: resolve image path --------------
def resolve_image_path(root, fname):
    """解析图像路径"""
    if fname is None:
        raise FileNotFoundError("Provided filename is None.")
    if os.path.isabs(fname) and os.path.exists(fname):
        return fname
    if os.path.exists(fname):
        return fname
    full = os.path.join(root, fname)
    if os.path.exists(full):
        return full
    for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        full2 = os.path.join(root, fname + ext)
        if os.path.exists(full2):
            return full2
    base = os.path.basename(fname)
    for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        full3 = os.path.join(root, base + ext)
        if os.path.exists(full3):
            return full3
    raise FileNotFoundError(f"Image for '{fname}' not found under '{root}'.")


# -------------- CBAM Attention Module --------------
class CBAM(nn.Module):
    """Convolutional Block Attention Module (基于论文描述实现)"""

    def __init__(self, channels, reduction=16):
        super().__init__()

        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        ca = self.channel_attention(x)
        x = x * ca

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(spatial_input)
        x = x * sa

        return x


# -------------- Sub-channel 1 (基于VGG/DNCNN) --------------
class SubChannel1(nn.Module):
    """子通道1：类似VGG的金字塔结构，用于提取浅层全局特征"""

    def __init__(self):
        super().__init__()

        # Conv1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)

        # Conv2-3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.cbam3 = CBAM(64)  # 在Conv3添加CBAM

        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Conv4-5
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU(inplace=True)

        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.relu5 = nn.ReLU(inplace=True)
        self.cbam5 = CBAM(128)  # 在Conv5添加CBAM

        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Conv6-8
        self.conv6 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.relu6 = nn.ReLU(inplace=True)

        self.conv7 = nn.Conv2d(256, 384, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(384)
        self.relu7 = nn.ReLU(inplace=True)
        self.cbam7 = CBAM(384)  # 在Conv7添加CBAM

        self.conv8 = nn.Conv2d(384, 384, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(384)
        self.relu8 = nn.ReLU(inplace=True)

        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        # Block 1
        x = self.relu1(self.conv1(x))

        # Block 2
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.cbam3(x)
        x = self.pool1(x)

        # Block 3
        x = self.relu4(self.bn4(self.conv4(x)))
        x = self.relu5(self.bn5(self.conv5(x)))
        x = self.cbam5(x)
        x = self.pool2(x)

        # Block 4
        x = self.relu6(self.bn6(self.conv6(x)))
        x = self.relu7(self.bn7(self.conv7(x)))
        x = self.cbam7(x)
        x = self.relu8(self.bn8(self.conv8(x)))
        x = self.pool3(x)

        return x


# -------------- Sub-channel 2 (带跳跃连接) --------------
class SubChannel2(nn.Module):
    """子通道2：深层网络，带跳跃连接，用于提取局部纹理特征"""

    def __init__(self):
        super().__init__()

        # Conv1 (7×7卷积)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=7, padding=3)
        self.relu1 = nn.ReLU(inplace=True)

        # Conv2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)

        # Conv3
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)

        # Conv4-5
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU(inplace=True)

        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.relu5 = nn.ReLU(inplace=True)

        # 跳跃连接: Conv1 -> Conv6
        self.conv6 = nn.Conv2d(32 + 128, 128, kernel_size=1)  # 1×1卷积融合特征
        self.bn6 = nn.BatchNorm2d(128)
        self.relu6 = nn.ReLU(inplace=True)
        self.cbam6 = CBAM(128)  # 在Conv6添加CBAM

        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Conv7-8
        self.conv7 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(256)
        self.relu7 = nn.ReLU(inplace=True)

        self.conv8 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(256)
        self.relu8 = nn.ReLU(inplace=True)
        self.cbam8 = CBAM(256)  # 在Conv8添加CBAM

        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Conv9-10
        self.conv9 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn9 = nn.BatchNorm2d(512)
        self.relu9 = nn.ReLU(inplace=True)

        self.conv10 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn10 = nn.BatchNorm2d(512)
        self.relu10 = nn.ReLU(inplace=True)
        self.cbam10 = CBAM(512)  # 在Conv10添加CBAM

        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Conv11-12
        self.conv11 = nn.Conv2d(512, 512, kernel_size=1)
        self.bn11 = nn.BatchNorm2d(512)
        self.relu11 = nn.ReLU(inplace=True)

        self.conv12 = nn.Conv2d(512, 1, kernel_size=1)
        self.relu12 = nn.ReLU(inplace=True)

    def forward(self, x):
        # 保存跳跃连接的特征
        conv1_out = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(conv1_out))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.relu4(self.bn4(self.conv4(x)))
        x = self.relu5(self.bn5(self.conv5(x)))

        # 跳跃连接: 将Conv1的输出与当前特征拼接
        conv1_resized = nn.functional.interpolate(conv1_out, size=x.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([conv1_resized, x], dim=1)
        x = self.relu6(self.bn6(self.conv6(x)))
        x = self.cbam6(x)
        x = self.pool1(x)

        # 后续层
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


# -------------- Dual-Channel Deep CNN --------------
class DCCNN(nn.Module):
    """双通道深度CNN烟雾浓度测量模型"""

    def __init__(self, dropout=0.5):
        super().__init__()

        # 两个子通道
        self.subchannel1 = SubChannel1()
        self.subchannel2 = SubChannel2()

        # 特征融合
        self.fusion_conv = nn.Conv2d(384 + 1, 256, kernel_size=1)  # 1×1卷积融合

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # 回归头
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
        # 两个子通道分别提取特征
        feat1 = self.subchannel1(x)  # [B, 384, H, W]
        feat2 = self.subchannel2(x)  # [B, 1, H, W]

        # 调整特征图大小使其一致
        if feat1.shape[2:] != feat2.shape[2:]:
            feat2 = nn.functional.interpolate(feat2, size=feat1.shape[2:],
                                              mode='bilinear', align_corners=False)

        # 特征拼接
        fused_feat = torch.cat([feat1, feat2], dim=1)  # [B, 385, H, W]

        # 特征融合
        fused_feat = self.fusion_conv(fused_feat)  # [B, 256, H, W]

        # 全局平均池化
        global_feat = self.global_pool(fused_feat)  # [B, 256, 1, 1]
        global_feat = global_feat.view(global_feat.size(0), -1)  # [B, 256]

        # 回归预测
        concentration = self.regressor(global_feat)  # [B, 1]

        return concentration


# -------------- Dataset for DCCNN --------------
class SmokeConcentrationDataset(Dataset):
    """烟雾浓度数据集（单输入）"""

    def __init__(self, df, img_root, transform=None,
                 smoke_col='smoke_img', concentration_col='concentration'):
        self.df = df.reset_index(drop=True)
        self.img_root = img_root
        self.transform = transform
        self.smoke_col = smoke_col
        self.concentration_col = concentration_col

        if self.transform is None:
            self.transform = T.Compose([
                T.Resize((IMG_SIZE, IMG_SIZE)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smoke_fname = row[self.smoke_col]
        smoke_path = resolve_image_path(self.img_root, smoke_fname)
        smoke_pil = Image.open(smoke_path).convert("RGB")
        smoke_t = self.transform(smoke_pil)

        if 'label' in self.df.columns:
            label = torch.tensor(row['label'], dtype=torch.float32).unsqueeze(0)
        else:
            concentration = row[self.concentration_col]
            if USE_LOG_LABEL:
                label = torch.tensor(np.log1p(concentration), dtype=torch.float32).unsqueeze(0)
            else:
                label = torch.tensor(concentration, dtype=torch.float32).unsqueeze(0)

        return smoke_t, label


# -------------- transforms --------------
smoke_train_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02)], p=0.6),
    T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.2),
    T.RandomAffine(degrees=5, translate=(0.05, 0.05)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
smoke_val_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# -------------- training / evaluation helpers --------------
def train_one_epoch(model, loader, opt, criterion, device):
    model.train()
    running_loss = 0.0
    for smoke_imgs, labels in loader:
        smoke_imgs = smoke_imgs.to(device)
        labels = labels.to(device)

        preds = model(smoke_imgs)
        loss = criterion(preds, labels)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        running_loss += loss.item() * smoke_imgs.size(0)
    return running_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    ys = []
    yps = []
    with torch.no_grad():
        for smoke_imgs, labels in loader:
            smoke_imgs = smoke_imgs.to(device)
            labels = labels.to(device)

            preds = model(smoke_imgs)
            ys.append(labels.cpu().numpy())
            yps.append(preds.cpu().numpy())
    y_true = np.vstack(ys).ravel()
    y_pred = np.vstack(yps).ravel()
    return y_true, y_pred


# -------------- plotting utilities (保持不变) --------------
def save_plot(fig, name):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches='tight')
    print(f"Saved figure: {path}")


def plot_loss_and_metrics(history):
    epochs = np.arange(1, len(history['train_loss']) + 1)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['learning_rates'], marker='o', markersize=3)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale('log')
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "learning_rate.png")
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['train_loss'], marker='o')
    plt.title("Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MAE (log-space)")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "train_loss.png")
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_rmse'], marker='o')
    plt.title("Validation RMSE (original scale)")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "val_rmse.png")
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_mae'], marker='o')
    plt.title("Validation MAE (original scale)")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "val_mae.png")
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_r2'], marker='o')
    plt.title("Validation R^2")
    plt.xlabel("Epoch")
    plt.ylabel("R^2")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "val_r2.png")
    plt.close(fig)


def plot_label_histogram(df):
    fig = plt.figure(figsize=(8, 5))
    plt.hist(df['concentration'].values, bins=40)
    plt.title("Label distribution (concentration)")
    plt.xlabel("Concentration")
    plt.ylabel("Count")
    save_plot(fig, "label_histogram.png")
    plt.close(fig)


def plot_true_vs_pred(y_true, y_pred, name="test_true_vs_pred.png"):
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, s=30)
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], '--', linewidth=1)
    coeffs = np.polyfit(y_true, y_pred, 1)
    line_x = np.linspace(mn, mx, 100)
    plt.plot(line_x, np.poly1d(coeffs)(line_x), linewidth=1)
    plt.xlabel("True concentration")
    plt.ylabel("Predicted concentration")
    plt.title("True vs Predicted (Test)")
    save_plot(fig, name)
    plt.close(fig)


def plot_residual_hist(residuals, name="residual_hist.png"):
    fig = plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=50)
    plt.title("Residuals histogram (pred - true)")
    plt.xlabel("Residual")
    plt.ylabel("Count")
    save_plot(fig, name)
    plt.close(fig)


def visualize_top_k_errors(test_df, y_true, y_pred, k=6):
    errors = np.abs(y_pred - y_true)
    idx_sorted = np.argsort(-errors)
    topk = idx_sorted[:k]
    cols = 3
    rows = (k + cols - 1) // cols
    fig = plt.figure(figsize=(cols * 5, rows * 4))
    for i, idx in enumerate(topk):
        row = test_df.iloc[idx]
        fname = row['smoke_img']
        true_v = y_true[idx]
        pred_v = y_pred[idx]
        img_path = resolve_image_path(IMAGE_ROOT, fname)
        smoke = Image.open(img_path).convert("RGB").resize((400, 400))
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(smoke)
        ax.axis("off")
        ax.set_title(f"{os.path.basename(fname)}\nTrue={true_v:.2f}, Pred={pred_v:.2f}\nErr={abs(pred_v - true_v):.2f}",
                     fontsize=12)
    save_plot(fig, f"top_{k}_errors_smoke_examples.png")
    plt.close(fig)


def get_valid_bins(df, value_col, min_samples_per_bin=2, max_bins=10):
    temp_df = df.copy()
    for n_bins in range(max_bins, 1, -1):
        temp_df['temp_bin'] = pd.cut(temp_df[value_col], bins=n_bins, labels=False, duplicates='drop')
        bin_counts = temp_df['temp_bin'].value_counts()
        if (bin_counts >= min_samples_per_bin).all():
            return n_bins
    return 2


# -------------- main --------------
def main():
    print(f"CUDA available: {torch.cuda.is_available()}")

    # load CSV
    df = pd.read_csv(DATA_CSV)
    required_cols = {'smoke_img', 'concentration'}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {required_cols}. Found: {list(df.columns)}")

    # create label column (log or linear)
    if USE_LOG_LABEL:
        df['label'] = np.log1p(df['concentration'].values)
    else:
        df['label'] = df['concentration'].values

    # ========== 数据集划分 ==========
    n_bins_full = get_valid_bins(df, 'concentration', min_samples_per_bin=2, max_bins=10)
    df['concentration_bin'] = pd.cut(df['concentration'], bins=n_bins_full, labels=False, duplicates='drop')

    bin_counts_full = df['concentration_bin'].value_counts()
    small_bins_full = bin_counts_full[bin_counts_full < 2].index.tolist()
    if small_bins_full:
        print(f"[Full Data] Found {len(small_bins_full)} small bins, merging...")
        for bin_idx in small_bins_full:
            target_bin = bin_idx + 1 if bin_idx < df['concentration_bin'].max() else bin_idx - 1
            df.loc[df['concentration_bin'] == bin_idx, 'concentration_bin'] = target_bin

    # 第一次分层划分
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, temp_idx = next(sss1.split(df, df['concentration_bin']))
    train_df = df.iloc[train_idx].drop('concentration_bin', axis=1).reset_index(drop=True)
    temp_df = df.iloc[temp_idx].copy().reset_index(drop=True)

    # 第二次分层划分
    n_bins_temp = get_valid_bins(temp_df, 'concentration', min_samples_per_bin=2, max_bins=5)
    temp_df['concentration_bin'] = pd.cut(temp_df['concentration'], bins=n_bins_temp, labels=False, duplicates='drop')

    bin_counts_temp = temp_df['concentration_bin'].value_counts()
    small_bins_temp = bin_counts_temp[bin_counts_temp < 2].index.tolist()
    if small_bins_temp:
        print(f"[Temp Data] Found {len(small_bins_temp)} small bins, merging...")
        for bin_idx in small_bins_temp:
            target_bin = bin_idx + 1 if bin_idx < temp_df['concentration_bin'].max() else bin_idx - 1
            temp_df.loc[temp_df['concentration_bin'] == bin_idx, 'concentration_bin'] = target_bin

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(sss2.split(temp_df, temp_df['concentration_bin']))
    val_df = temp_df.iloc[val_idx].drop('concentration_bin', axis=1).reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].drop('concentration_bin', axis=1).reset_index(drop=True)

    # datasets and loaders
    train_ds = SmokeConcentrationDataset(train_df, IMAGE_ROOT, transform=smoke_train_tf)
    val_ds = SmokeConcentrationDataset(val_df, IMAGE_ROOT, transform=smoke_val_tf)
    test_ds = SmokeConcentrationDataset(test_df, IMAGE_ROOT, transform=smoke_val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=max(0, NUM_WORKERS // 2),
                            pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=max(0, NUM_WORKERS // 2),
                             pin_memory=True)

    # 使用DCCNN模型
    model = DCCNN(dropout=0.5).to(DEVICE)
    print("Using Dual-Channel Deep CNN (DCCNN) for smoke concentration measurement")

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # 学习率调度
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=WARMUP_EPOCHS
    )

    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS - WARMUP_EPOCHS,
        eta_min=MIN_LR
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[WARMUP_EPOCHS]
    )

    # 训练历史记录
    best_val_rmse = 1e9
    best_val_mae = 1e9
    no_improve_count = 0
    history = {
        'train_loss': [],
        'val_rmse': [],
        'val_mae': [],
        'val_r2': [],
        'learning_rates': []
    }

    for epoch in range(1, NUM_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rates'].append(current_lr)

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        y_val, y_val_pred = evaluate(model, val_loader, DEVICE)

        if USE_LOG_LABEL:
            y_val_true_orig = np.expm1(y_val)
            y_val_pred_orig = np.expm1(y_val_pred)
        else:
            y_val_true_orig = y_val
            y_val_pred_orig = y_val_pred

        val_rmse = math.sqrt(mean_squared_error(y_val_true_orig, y_val_pred_orig))
        val_mae = mean_absolute_error(y_val_true_orig, y_val_pred_orig)
        val_r2 = r2_score(y_val_true_orig, y_val_pred_orig)

        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_rmse'].append(val_rmse)
        history['val_mae'].append(val_mae)
        history['val_r2'].append(val_r2)

        print(
            f"Epoch {epoch}/{NUM_EPOCHS}  train_loss={train_loss:.4f}  val_rmse={val_rmse:.4f}  val_mae={val_mae:.4f}  r2={val_r2:.4f}  lr={current_lr:.8f}")

        # 早停逻辑
        improved = False
        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            improved = True
        if val_mae < best_val_mae - 1e-6:
            best_val_mae = val_mae
            improved = True

        if improved:
            no_improve_count = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_rmse': best_val_rmse,
                'best_val_mae': best_val_mae,
            }, MODEL_SAVE)
            print("  -> saved best model")
        else:
            no_improve_count += 1
            print(f"  no improvement counter: {no_improve_count}/{EARLY_STOP_PATIENCE}")
            if no_improve_count >= EARLY_STOP_PATIENCE:
                print(f"Early stopping triggered (no improvement for {EARLY_STOP_PATIENCE} epochs).")
                break

    # 保存训练历史
    hist_csv = os.path.join(RESULTS_DIR, "training_history.csv")
    with open(hist_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_rmse", "val_mae", "val_r2", "learning_rate"])
        for i in range(len(history['train_loss'])):
            writer.writerow([
                i + 1,
                history['train_loss'][i],
                history['val_rmse'][i],
                history['val_mae'][i],
                history['val_r2'][i],
                history['learning_rates'][i]
            ])
    print(f"Saved training history to {hist_csv}")

    # 绘图
    plot_label_histogram(df)
    plot_loss_and_metrics(history)

    # 测试集评估
    if not os.path.exists(MODEL_SAVE):
        raise FileNotFoundError(f"Model checkpoint {MODEL_SAVE} not found.")
    ckpt = torch.load(MODEL_SAVE, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    y_test, y_test_pred = evaluate(model, test_loader, DEVICE)
    if USE_LOG_LABEL:
        y_test_true_orig = np.expm1(y_test)
        y_test_pred_orig = np.expm1(y_test_pred)
    else:
        y_test_true_orig = y_test
        y_test_pred_orig = y_test_pred

    test_rmse = math.sqrt(mean_squared_error(y_test_true_orig, y_test_pred_orig))
    test_mae = mean_absolute_error(y_test_true_orig, y_test_pred_orig)
    test_r2 = r2_score(y_test_true_orig, y_test_pred_orig)
    print("Test RMSE:", test_rmse)
    print("Test MAE:", test_mae)
    print("Test R2:", test_r2)

    # 测试集绘图
    plot_true_vs_pred(y_test_true_orig, y_test_pred_orig, name="test_true_vs_pred.png")
    residuals = y_test_pred_orig - y_test_true_orig
    plot_residual_hist(residuals, name="test_residual_hist.png")
    visualize_top_k_errors(test_df, y_test_true_orig, y_test_pred_orig, k=6)

    print("All plots saved into:", RESULTS_DIR)


if __name__ == "__main__":
    main()