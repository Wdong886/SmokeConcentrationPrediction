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
import torchvision.models as models
from torchvision.models.feature_extraction import create_feature_extractor
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import matplotlib.pyplot as plt
import csv

# -------------- CONFIG --------------
# CSV should have columns: baseline_img, smoke_img, concentration
DATA_CSV = "../data/sample_test/label.csv"
IMAGE_ROOT = ""  # used as root to resolve image paths
BATCH_SIZE = 16
IMG_SIZE = 320
NUM_EPOCHS = 500
LR = 1e-4
WEIGHT_DECAY = 5e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_SAVE = "../results/single_branch_regressor/best_single_branch_model.pth"
USE_LOG_LABEL = True
NUM_WORKERS = 4
FREEZE_BACKBONE_STAGES = True

# Early stopping patience
EARLY_STOP_PATIENCE = 30

# 学习率调度参数
WARMUP_EPOCHS = 5
MIN_LR = 1e-6

# Results folder for plots / CSV
RESULTS_DIR = "../results/single_branch_regressor"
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
    """
    Try to resolve an image path. If fname is absolute and exists, return it.
    Otherwise try combining with root and also try common extensions if needed.
    """
    if fname is None:
        raise FileNotFoundError("Provided filename is None.")
    # if it's already absolute or exists as given
    if os.path.isabs(fname) and os.path.exists(fname):
        return fname
    if os.path.exists(fname):
        return fname
    # join with root
    full = os.path.join(root, fname)
    if os.path.exists(full):
        return full
    # try common extensions
    for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        full2 = os.path.join(root, fname + ext)
        if os.path.exists(full2):
            return full2
    # try fname without directory (basename)
    base = os.path.basename(fname)
    for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        full3 = os.path.join(root, base + ext)
        if os.path.exists(full3):
            return full3
    raise FileNotFoundError(f"Image for '{fname}' not found under '{root}' (tried common extensions).")


# -------------- Single Branch Dataset --------------
class SmokeSingleDataset(Dataset):
    """
    Single branch dataset that only uses smoke images for concentration regression.
    Expect df to have columns: 'smoke_img', 'concentration' (and optionally 'label' if precomputed).
    """

    def __init__(self, df, img_root, smoke_transform=None, smoke_col='smoke_img', label_col='label',
                 concentration_col='concentration'):
        self.df = df.reset_index(drop=True)
        self.img_root = img_root
        self.smoke_transform = smoke_transform
        self.smoke_col = smoke_col
        self.label_col = label_col
        self.concentration_col = concentration_col

        # If smoke transforms are not provided, provide a reasonable default
        if self.smoke_transform is None:
            self.smoke_transform = T.Compose([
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
        smoke_t = self.smoke_transform(smoke_pil)

        label = torch.tensor(row[self.label_col], dtype=torch.float32).unsqueeze(0)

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


# -------------- Single Branch Model --------------
class SingleBranchRegressor(nn.Module):
    def __init__(self, pretrained=True, head_dim=512, dropout=0.3, device='cpu'):
        super().__init__()
        # Load pretrained ResNet-50
        base_resnet = models.resnet50(pretrained=pretrained)

        # Remove the original classification head
        self.backbone = nn.Sequential(*list(base_resnet.children())[:-1])

        # Get the feature dimension (2048 for ResNet-50)
        self.feature_dim = base_resnet.fc.in_features

        # Regression head
        self.head = nn.Sequential(
            nn.Linear(self.feature_dim, head_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 1)
        )
        self.device = device

    def forward(self, smoke_img):
        # Extract features using ResNet-50 backbone
        features = self.backbone(smoke_img)
        features = features.view(features.size(0), -1)  # Flatten

        # Regression output
        out = self.head(features)
        return out


# -------------- training / evaluation helpers --------------
def train_one_epoch(model, loader, opt, criterion, device):
    model.train()
    running_loss = 0.0
    for item in loader:
        smoke_imgs = item[0].to(device)
        labels = item[1].to(device)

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
        for item in loader:
            smoke_imgs = item[0].to(device)
            labels = item[1].to(device)

            preds = model(smoke_imgs)
            ys.append(labels.cpu().numpy())
            yps.append(preds.cpu().numpy())
    y_true = np.vstack(ys).ravel()
    y_pred = np.vstack(yps).ravel()
    return y_true, y_pred


# -------------- plotting utilities --------------
def save_plot(fig, name):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches='tight')
    print(f"Saved figure: {path}")


def plot_loss_and_metrics(history):
    epochs = np.arange(1, len(history['train_loss']) + 1)

    # 绘制学习率变化曲线
    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['learning_rates'], marker='o', markersize=3)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale('log')
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "learning_rate.png")
    plt.close(fig)

    # train loss
    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['train_loss'], marker='o')
    plt.title("Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MAE (log-space)")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "train_loss.png")
    plt.close(fig)

    # val RMSE
    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_rmse'], marker='o')
    plt.title("Validation RMSE (original scale)")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "val_rmse.png")
    plt.close(fig)

    # val MAE
    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_mae'], marker='o')
    plt.title("Validation MAE (original scale)")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_plot(fig, "val_mae.png")
    plt.close(fig)

    # val R2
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
    # regression fit line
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
    """
    test_df must be aligned with y_true/y_pred order (DataLoader shuffle=False).
    test_df must contain column: 'smoke_img'.
    """
    errors = np.abs(y_pred - y_true)
    idx_sorted = np.argsort(-errors)  # descending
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


# 新增：动态确定合适的分箱数量
def get_valid_bins(df, value_col, min_samples_per_bin=2, max_bins=10):
    """
    动态确定分箱数量，确保每个分箱至少有min_samples_per_bin个样本
    """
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

    # ========== 第一次划分：训练集 + 临时集 ==========
    n_bins_full = get_valid_bins(df, 'concentration', min_samples_per_bin=2, max_bins=10)
    df['concentration_bin'] = pd.cut(df['concentration'], bins=n_bins_full, labels=False, duplicates='drop')

    # 检查并合并全量数据中的小分箱
    bin_counts_full = df['concentration_bin'].value_counts()
    small_bins_full = bin_counts_full[bin_counts_full < 2].index.tolist()
    if small_bins_full:
        print(f"[Full Data] Found {len(small_bins_full)} small bins, merging...")
        for bin_idx in small_bins_full:
            target_bin = bin_idx + 1 if bin_idx < df['concentration_bin'].max() else bin_idx - 1
            df.loc[df['concentration_bin'] == bin_idx, 'concentration_bin'] = target_bin

    # 第一次分层划分（训练集 vs 临时集）
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, temp_idx = next(sss1.split(df, df['concentration_bin']))
    train_df = df.iloc[train_idx].drop('concentration_bin', axis=1).reset_index(drop=True)
    temp_df = df.iloc[temp_idx].copy().reset_index(drop=True)

    # ========== 第二次划分：验证集 + 测试集 ==========
    n_bins_temp = get_valid_bins(temp_df, 'concentration', min_samples_per_bin=2, max_bins=5)
    temp_df['concentration_bin'] = pd.cut(temp_df['concentration'], bins=n_bins_temp, labels=False, duplicates='drop')

    # 检查并合并临时集中的小分箱
    bin_counts_temp = temp_df['concentration_bin'].value_counts()
    small_bins_temp = bin_counts_temp[bin_counts_temp < 2].index.tolist()
    if small_bins_temp:
        print(f"[Temp Data] Found {len(small_bins_temp)} small bins, merging...")
        for bin_idx in small_bins_temp:
            target_bin = bin_idx + 1 if bin_idx < temp_df['concentration_bin'].max() else bin_idx - 1
            temp_df.loc[temp_df['concentration_bin'] == bin_idx, 'concentration_bin'] = target_bin

    # 第二次分层划分（验证集 vs 测试集）
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(sss2.split(temp_df, temp_df['concentration_bin']))
    val_df = temp_df.iloc[val_idx].drop('concentration_bin', axis=1).reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].drop('concentration_bin', axis=1).reset_index(drop=True)

    # datasets and loaders
    train_ds = SmokeSingleDataset(train_df, IMAGE_ROOT, smoke_transform=smoke_train_tf)
    val_ds = SmokeSingleDataset(val_df, IMAGE_ROOT, smoke_transform=smoke_val_tf)
    test_ds = SmokeSingleDataset(test_df, IMAGE_ROOT, smoke_transform=smoke_val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=max(0, NUM_WORKERS // 2),
                            pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=max(0, NUM_WORKERS // 2),
                             pin_memory=True)

    # model - Single Branch ResNet-50
    model = SingleBranchRegressor(pretrained=True, head_dim=512, dropout=0.3, device=DEVICE).to(DEVICE)

    # freeze early layers if desired
    if FREEZE_BACKBONE_STAGES:
        # Freeze all backbone layers except the final regression head
        for name, p in model.backbone.named_parameters():
            p.requires_grad = False
        print("Frozen backbone layers, only training regression head.")

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)

    # Warmup + 余弦退火学习率调度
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

    # 早停设置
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
        # 记录当前学习率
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

        # 更新学习率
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

    # save training history CSV for reproducibility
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

    # plotting
    plot_label_histogram(df)
    plot_loss_and_metrics(history)

    # evaluate on test set using best model
    if not os.path.exists(MODEL_SAVE):
        raise FileNotFoundError(f"Model checkpoint {MODEL_SAVE} not found. No model to evaluate on test set.")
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

    # plots for test set
    plot_true_vs_pred(y_test_true_orig, y_test_pred_orig, name="test_true_vs_pred.png")
    residuals = y_test_pred_orig - y_test_true_orig
    plot_residual_hist(residuals, name="test_residual_hist.png")

    # visualize top-k worst samples
    visualize_top_k_errors(test_df, y_test_true_orig, y_test_pred_orig, k=6)

    print("All plots saved into:", RESULTS_DIR)


if __name__ == "__main__":
    main()