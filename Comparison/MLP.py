import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import backend as K  # 导入Keras后端
import joblib

# --------------------------
# 1. 基础设置：中文字体+结果目录创建
# --------------------------
# 中文字体配置（解决乱码）
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Zen Hei", "Heiti TC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelsize"] = 16
plt.rcParams["axes.titlesize"] = 20
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["legend.fontsize"] = 14
plt.rcParams["axes.linewidth"] = 2.0
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["xtick.major.width"] = 2.0
plt.rcParams["ytick.major.width"] = 2.0

# 创建MLP结果目录（自动创建不存在的目录）
result_dir = 'compareResult/MLP'
if not os.path.exists(result_dir):
    os.makedirs(result_dir)


# --------------------------
# 2. 自定义R²指标（兼容低版本TensorFlow）
# --------------------------
def r2_score(y_true, y_pred):
    """
    自定义R²决定系数指标
    R² = 1 - (SS_res / SS_tot)
    其中SS_res是残差平方和，SS_tot是总平方和
    """
    SS_res = K.sum(K.square(y_true - y_pred))
    SS_tot = K.sum(K.square(y_true - K.mean(y_true)))
    # 加入微小值防止除零错误
    return 1 - SS_res / (SS_tot + K.epsilon())


# --------------------------
# 3. 数据加载与预处理（完全复用分箱划分逻辑）
# --------------------------
# 读取数据（兼容gbk/latin-1编码）
try:
    df = pd.read_csv('../data/sample.csv', encoding='gbk')
except UnicodeDecodeError:
    try:
        df = pd.read_csv('../data/sample.csv', encoding='latin-1')
    except:
        df = pd.read_csv('../data/sample.csv')

# 拆分特征（X）、标签（y）与特征名称（用于贡献度分析）
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
feature_names = df.columns[:-1].tolist()
input_dim = X.shape[1]  # MLP输入层维度（等于特征数量）

# 特征缩放（MLP对特征尺度敏感，必须保留）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------
# 4. 分箱分层划分数据集（与前两模型完全一致）
# --------------------------
# 自动计算分箱数量（平方根法则+最小5箱）
num_bins = int(np.sqrt(len(y)))
if num_bins < 5:
    num_bins = 5

# 标签分箱（连续转离散，用于分层抽样）
y_bins = pd.cut(y, bins=num_bins, labels=False)

# 打印分箱信息
print("=" * 50)
print("数据集分箱信息:")
print(f"总样本数: {len(y)} | 分箱数量: {num_bins} | MLP输入维度: {input_dim}")
bin_counts = pd.Series(y_bins).value_counts().sort_index()
for bin_idx, count in bin_counts.items():
    print(f"分箱 {bin_idx}: {count} 个样本 ({count / len(y) * 100:.1f}%)")

# 第一步：划分「训练验证集」与「测试集」（分层抽样）
X_train_val, X_test, y_train_val, y_test, bins_train_val, bins_test = train_test_split(
    X_scaled, y, y_bins,
    test_size=0.1,
    random_state=42,
    stratify=y_bins
)

# 第二步：划分「训练集」与「验证集」（分层抽样）
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.111,  # 最终比例：训练80%、验证10%、测试10%
    random_state=42,
    stratify=bins_train_val
)

# 验证分箱分布一致性
print("\n各数据集分箱分布验证（比例，保留3位小数）:")
train_dist = pd.Series(pd.cut(y_train, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(
    3).values
val_dist = pd.Series(pd.cut(y_val, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(
    3).values
test_dist = pd.Series(pd.cut(y_test, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(
    3).values
print(f"训练集: {train_dist}")
print(f"验证集: {val_dist}")
print(f"测试集: {test_dist}")
print("=" * 50)


# --------------------------
# 5. MLP模型构建与训练（适配回归任务）
# --------------------------
# 定义MLP模型（输入层→隐藏层→输出层，含正则化）
def build_mlp(input_dim):
    model = Sequential([
        # 输入层+第一隐藏层（含批量归一化）
        Dense(128, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),  # 加速训练+缓解过拟合
        Dropout(0.3),  # 随机失活30%神经元

        # 第二隐藏层
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),  # 随机失活20%神经元

        # 第三隐藏层
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.1),  # 随机失活10%神经元

        # 输出层（回归任务用线性激活）
        Dense(1, activation='linear')
    ])
    return model


# 初始化并编译模型
mlp_model = build_mlp(input_dim)
optimizer = Adam(learning_rate=0.001)  # MLP常用学习率
mlp_model.compile(
    optimizer=optimizer,
    loss='mean_squared_error',  # 回归任务损失：均方误差
    metrics=['mean_absolute_error', r2_score]  # 使用自定义R²指标
)

# 打印模型结构
print("\nMLP模型结构:")
mlp_model.summary()

# 定义训练回调（早停+学习率衰减，防止过拟合）
callbacks = [
    # 早停：验证集R2连续15轮无提升则停止，恢复最优权重
    EarlyStopping(
        monitor='val_r2_score',  # 注意这里指标名称是自定义函数名
        patience=15,
        restore_best_weights=True,
        mode='max',
        verbose=1
    ),
    # 学习率衰减：验证集损失连续5轮无提升则降为原来的1/5
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
]

# 训练模型
print("\n开始训练MLP模型...")
history = mlp_model.fit(
    X_train, y_train,
    epochs=300,  # 最大训练轮数
    batch_size=32,  # 批次大小（适配MLP训练效率）
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)

# 验证集初步评估
val_loss, val_mae, val_r2 = mlp_model.evaluate(X_val, y_val, verbose=0)
print(f"\n验证集评估结果:")
print(f"RMSE: {np.sqrt(val_loss):.4f} | MAE: {val_mae:.4f} | R2: {val_r2:.4f}")

# --------------------------
# 6. 测试集预测与核心指标评价（与前两模型对齐）
# --------------------------
# 测试集预测
y_pred = mlp_model.predict(X_test, verbose=0).flatten()  # 展平预测结果（匹配标签维度）

# 计算核心评价指标
test_mse = mean_squared_error(y_test, y_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)  # 使用sklearn的R²计算函数

# 打印测试集结果
print("\n" + "=" * 50)
print("MLP模型测试集最终评价:")
print(f"RMSE（均方根误差）: {test_rmse:.4f}")
print(f"MAE（平均绝对误差）: {test_mae:.4f}")
print(f"R2（决定系数）: {test_r2:.4f}")
print("=" * 50)

# --------------------------
# 7. 结果可视化（4个子图+训练曲线，风格统一）
# --------------------------
# 子图1-4：预测结果分析（与前两模型布局一致）
plt.figure(figsize=(14, 12))

# 子图1：实际值 vs 预测值（MLP用蓝色系区分）
plt.subplot(2, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.7, s=60, color='#3498DB')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--', linewidth=2)
plt.xlabel('实际烟雾浓度', fontweight='bold')
plt.ylabel('预测烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(a) 实际值与预测值对比', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图2：残差分析
plt.subplot(2, 2, 2)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.7, s=60, color='#E67E22')
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('预测值', fontweight='bold')
plt.ylabel('残差', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(b) 残差分析', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图3：残差分布
plt.subplot(2, 2, 3)
plt.hist(residuals, bins=30, alpha=0.7, color='#2ECC71', linewidth=2, edgecolor='black')
plt.xlabel('残差值', fontweight='bold')
plt.ylabel('频率', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(c) 残差分布', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图4：排序后的实际值与预测值
plt.subplot(2, 2, 4)
sorted_indices = np.argsort(y_test)
sorted_y_test = y_test[sorted_indices]
sorted_y_pred = y_pred[sorted_indices]
plt.plot(sorted_y_test, label='实际值', alpha=0.8, linewidth=2.5, color='#9B59B6')
plt.plot(sorted_y_pred, label='预测值', alpha=0.8, linewidth=2.5, color='#3498DB')
plt.xlabel('排序后样本索引', fontweight='bold')
plt.ylabel('烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.legend(loc='best')
plt.text(0.5, -0.25, '(d) 排序后实际值与预测值', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 保存预测结果图表
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{result_dir}/mlp_prediction_results.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"\n预测结果图表已保存为: {result_dir}/mlp_prediction_results.png")

# 额外子图：MLP训练曲线（监控损失与R2变化）
plt.figure(figsize=(14, 6))

# 子图A：训练/验证损失曲线
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='训练损失', linewidth=2.5, color='#3498DB')
plt.plot(history.history['val_loss'], label='验证损失', linewidth=2.5, color='#E74C3C')
plt.xlabel('训练轮数', fontweight='bold')
plt.ylabel('均方误差（MSE）', fontweight='bold')
plt.tick_params(width=2)
plt.legend(loc='best')
plt.title('MLP训练-验证损失曲线', fontweight='bold', fontsize=16)

# 子图B：训练/验证R2曲线
plt.subplot(1, 2, 2)
plt.plot(history.history['r2_score'], label='训练R2', linewidth=2.5, color='#3498DB')  # 注意这里的键名变化
plt.plot(history.history['val_r2_score'], label='验证R2', linewidth=2.5, color='#E74C3C')  # 注意这里的键名变化
plt.xlabel('训练轮数', fontweight='bold')
plt.ylabel('决定系数（R2）', fontweight='bold')
plt.tick_params(width=2)
plt.legend(loc='best')
plt.title('MLP训练-验证R2曲线', fontweight='bold', fontsize=16)

# 保存训练曲线图表
plt.tight_layout()
plt.savefig(f'{result_dir}/mlp_training_curves.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"训练曲线图表已保存为: {result_dir}/mlp_training_curves.png")


# --------------------------
# 8. MLP特征贡献度分析（替代树模型的特征重要性）
# --------------------------
# MLP无天然特征重要性，用「特征对输出的梯度均值」近似贡献度
def calculate_mlp_feature_contribution(model, X, feature_names):
    # 构建梯度计算图
    X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(X_tensor)
        y_pred_tensor = model(X_tensor)

    # 计算每个特征对输出的梯度（形状：[样本数, 特征数]）
    gradients = tape.gradient(y_pred_tensor, X_tensor).numpy()
    # 取梯度绝对值的均值作为特征贡献度（消除正负抵消）
    feature_contribution = np.mean(np.abs(gradients), axis=0)
    # 归一化（使贡献度总和为1，便于对比）
    feature_contribution = feature_contribution / np.sum(feature_contribution)

    # 按贡献度降序排序
    sorted_idx = np.argsort(feature_contribution)[::-1]
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_contribution = feature_contribution[sorted_idx]

    return sorted_features, sorted_contribution


# 计算特征贡献度（用训练集样本）
sorted_features, sorted_contribution = calculate_mlp_feature_contribution(
    mlp_model, X_train, feature_names
)

# 可视化特征贡献度
plt.figure(figsize=(12, 8))
plt.barh(range(len(sorted_contribution)), sorted_contribution, color='#3498DB', alpha=0.8)
plt.yticks(range(len(sorted_contribution)), sorted_features, fontsize=12)
plt.xlabel('特征贡献度（归一化）', fontweight='bold', fontsize=16)
plt.title('MLP模型 - 特征贡献度排序', fontweight='bold', fontsize=18, pad=20)
plt.tick_params(width=2)
plt.gca().invert_yaxis()  # 贡献度最高的在顶部
plt.tight_layout()
plt.savefig(f'{result_dir}/mlp_feature_contribution.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"特征贡献度图表已保存为: {result_dir}/mlp_feature_contribution.png")

# --------------------------
# 9. 结果与模型保存（所有文件存入compareResult/MLP）
# --------------------------
# 保存1：实际值-预测值-残差数据
result_df = pd.DataFrame({
    '实际烟雾浓度': y_test,
    '预测烟雾浓度': y_pred,
    '残差': residuals
})
result_df.to_csv(f'{result_dir}/mlp_actual_vs_predicted.csv', index=False, encoding='utf-8-sig')

# 保存2：特征贡献度数据
contribution_df = pd.DataFrame({
    '特征名称': sorted_features,
    '归一化贡献度': sorted_contribution,
    '贡献度排名': range(1, len(sorted_features) + 1)
})
contribution_df.to_csv(f'{result_dir}/mlp_feature_contribution.csv', index=False, encoding='utf-8-sig')

# 保存3：训练日志（损失、R2变化）
train_log_df = pd.DataFrame({
    '训练轮数': range(1, len(history.history['loss']) + 1),
    '训练损失': history.history['loss'],
    '验证损失': history.history['val_loss'],
    '训练MAE': history.history['mean_absolute_error'],
    '验证MAE': history.history['val_mean_absolute_error'],
    '训练R2': history.history['r2_score'],  # 注意这里的键名变化
    '验证R2': history.history['val_r2_score']  # 注意这里的键名变化
})
train_log_df.to_csv(f'{result_dir}/mlp_training_log.csv', index=False, encoding='utf-8-sig')

# 保存4：MLP模型与特征缩放器
mlp_model.save(f'{result_dir}/mlp_smoke_detection_model.h5')  # 保存Keras模型
joblib.dump(scaler, f'{result_dir}/mlp_scaler.pkl')  # 保存缩放器

# 打印保存信息
print("\n" + "=" * 50)
print("MLP文件保存完成:")
print(f"1. 预测结果数据: {result_dir}/mlp_actual_vs_predicted.csv")
print(f"2. 特征贡献度数据: {result_dir}/mlp_feature_contribution.csv")
print(f"3. 训练日志: {result_dir}/mlp_training_log.csv")
print(f"4. MLP模型: {result_dir}/mlp_smoke_detection_model.h5")
print(f"5. 特征缩放器: {result_dir}/mlp_scaler.pkl")
print("=" * 50)
