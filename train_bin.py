import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout, LeakyReLU, Input, Multiply, Activation, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import L1L2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.utils import plot_model

# 设置中文字体显示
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

# 1. 数据加载与预处理
try:
    df = pd.read_csv('data/sample.csv', encoding='gbk')
except UnicodeDecodeError:
    try:
        df = pd.read_csv('data/sample.csv', encoding='latin-1')
    except:
        df = pd.read_csv('data/sample.csv')

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 特征缩放
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------
# 分箱划分策略 - 核心修改部分
# --------------------------
# 根据标签值创建分箱，用于分层抽样
# 自动计算合适的分箱数量
num_bins = int(np.sqrt(len(y)))  # 使用平方根法则确定分箱数量
if num_bins < 5:  # 确保至少有5个分箱
    num_bins = 5

# 创建标签分箱
y_bins = pd.cut(y, bins=num_bins, labels=False)

# 打印分箱信息
print(f"数据集分箱信息:")
print(f"分箱数量: {num_bins}")
bin_counts = pd.Series(y_bins).value_counts().sort_index()
for bin_idx, count in bin_counts.items():
    print(f"分箱 {bin_idx}: {count} 个样本 ({count/len(y)*100:.1f}%)")

# 第一步：先划分测试集（使用分箱标签进行分层）
X_train_val, X_test, y_train_val, y_test, bins_train_val, bins_test = train_test_split(
    X_scaled, y, y_bins,
    test_size=0.1,
    random_state=42,
    stratify=y_bins  # 基于分箱结果进行分层抽样
)

# 第二步：从训练验证集中划分训练集和验证集（同样使用分箱标签）
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.111,
    random_state=42,
    stratify=bins_train_val  # 基于分箱结果进行分层抽样
)

# 验证各数据集的分箱分布
print("\n各数据集分箱分布验证:")
print("训练集分箱分布:", pd.Series(pd.cut(y_train, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values)
print("验证集分箱分布:", pd.Series(pd.cut(y_val, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values)
print("测试集分箱分布:", pd.Series(pd.cut(y_test, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values)


# 2. 自定义R²指标
def r2_metric(y_true, y_pred):
    SS_res = tf.reduce_sum(tf.square(y_true - y_pred))
    SS_tot = tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true)))
    return 1 - SS_res / (SS_tot + tf.keras.backend.epsilon() * tf.reduce_sum(tf.square(tf.reduce_mean(y_true))))


# 3. 改进的注意力机制
def create_multi_head_attention(inputs, num_heads=2):
    input_dim = inputs.shape[-1]
    head_dim = input_dim // num_heads

    attention_heads = []
    for _ in range(num_heads):
        attention = Dense(input_dim, activation='softmax')(inputs)
        attention_head = Multiply()([inputs, attention])
        attention_heads.append(attention_head)

    if num_heads > 1:
        concatenated = tf.concat(attention_heads, axis=-1)
        attention_output = Dense(input_dim, activation='linear')(concatenated)
    else:
        attention_output = attention_heads[0]

    return attention_output


def channel_attention(input_feature, ratio=8):
    channel = input_feature.shape[-1]

    avg_pool = tf.reduce_mean(input_feature, axis=1, keepdims=True)
    max_pool = tf.reduce_max(input_feature, axis=1, keepdims=True)

    def shared_dense(x):
        x = Dense(channel // ratio, activation='relu', kernel_initializer='he_normal', use_bias=True)(x)
        return Dense(channel, activation='sigmoid', kernel_initializer='he_normal', use_bias=True)(x)

    avg_out = shared_dense(avg_pool)
    max_out = shared_dense(max_pool)

    output = avg_out + max_out
    return Multiply()([input_feature, output])


# 4. 创建带残差连接和改进注意力机制的模型
def create_improved_model(input_shape):
    inputs = Input(shape=input_shape)

    x = create_multi_head_attention(inputs, num_heads=2)

    # 残差块1
    residual = Dense(256)(x)
    x = Dense(256, kernel_regularizer=L1L2(l1=1e-5, l2=1e-4))(x)
    x = LeakyReLU(alpha=0.1)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Add()([x, residual])

    # 残差块2
    residual = Dense(128)(x)
    x = Dense(128, kernel_regularizer=L1L2(l1=1e-5, l2=1e-4))(x)
    x = LeakyReLU(alpha=0.1)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.25)(x)
    x = Add()([x, residual])

    # 通道注意力
    x = channel_attention(x)

    # 残差块3
    residual = Dense(64)(x)
    x = Dense(64, kernel_regularizer=L1L2(l1=1e-5, l2=1e-4))(x)
    x = LeakyReLU(alpha=0.1)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Add()([x, residual])

    # 残差块4
    residual = Dense(32)(x)
    x = Dense(32, kernel_regularizer=L1L2(l1=1e-5, l2=1e-4))(x)
    x = LeakyReLU(alpha=0.1)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.15)(x)
    x = Add()([x, residual])

    outputs = Dense(1, activation='linear')(x)

    model = Model(inputs=inputs, outputs=outputs)
    return model


# 5. 学习率预热调度器
def lr_schedule(epoch):
    initial_lr = 1e-5
    warmup_epochs = 5
    if epoch < warmup_epochs:
        return initial_lr * (epoch + 1) / warmup_epochs
    else:
        return 8e-4 * 0.95 ** ((epoch - warmup_epochs) // 3)


# 6. 创建并编译模型
model = create_improved_model((X_train.shape[1],))
optimizer = Adam(learning_rate=8e-4, clipvalue=1.0)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae', r2_metric])

model.summary()

# 绘制模型结构并保存
plot_model(
    model,
    to_file='result/smoke_detection_model.png',
    show_shapes=True,
    show_layer_names=True,
    rankdir='TB',
    expand_nested=True,
    dpi=300
)

print("模型结构已保存为 'result/smoke_detection_model.png'")

# 7. 改进的回调策略
early_stopping = EarlyStopping(
    monitor='val_r2_metric',
    patience=100,
    restore_best_weights=True,
    mode='max',
    verbose=1
)

lr_scheduler = LearningRateScheduler(lr_schedule)

lr_reducer = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=10,
    min_lr=1e-7,
    verbose=1
)

# 8. 训练模型
history = model.fit(
    X_train, y_train,
    epochs=400,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping, lr_scheduler, lr_reducer],
    verbose=1
)

# 提取最后一轮的R²值
final_train_r2 = history.history['r2_metric'][-1]
final_val_r2 = history.history['val_r2_metric'][-1]

print(f"\n最终训练集R2: {final_train_r2:.4f}")
print(f"最终验证集R2: {final_val_r2:.4f}")

# 保存训练信息到CSV
history_dict = history.history
epochs = range(1, len(history_dict['loss']) + 1)

train_log = pd.DataFrame({
    'Epoch': epochs,
    'loss': history_dict['loss'],
    'mae': history_dict['mae'],
    'r2_metric': history_dict['r2_metric'],
    'val_loss': history_dict['val_loss'],
    'val_mae': history_dict['val_mae'],
    'val_r2_metric': history_dict['val_r2_metric']
})

train_log.to_csv('result/training_log.csv', index=False, encoding='utf-8-sig')
print("训练日志已保存为 'result/training_log.csv'")


# 9. 模型评估
y_pred = model.predict(X_test).flatten()
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n优化模型评估:")
print(f"RMSE = {rmse:.4f}")
print(f"R2 = {r2:.4f}")

# 10. 训练过程可视化
plt.figure(figsize=(14, 12))

# 图1：实际值 vs 预测值
plt.subplot(2, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.7, s=60)
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--', linewidth=2)
plt.xlabel('实际烟雾浓度', fontweight='bold')
plt.ylabel('预测烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(a) 实际值与预测值对比', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=20, fontweight='bold')

# 保存图1数据
df_actual_vs_pred = pd.DataFrame({
    '实际烟雾浓度': y_test,
    '预测烟雾浓度': y_pred
})
df_actual_vs_pred.to_csv('result/actual_vs_predicted.csv', index=False, encoding='utf-8-sig')
print("实际值与预测值数据已保存为 'result/actual_vs_predicted.csv'")

# 图2：残差分析
plt.subplot(2, 2, 2)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.7, s=60)
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('预测值', fontweight='bold')
plt.ylabel('残差', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(b) 残差分析', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=20, fontweight='bold')

# 保存图2数据
df_residuals = pd.DataFrame({
    '预测值': y_pred,
    '残差': residuals
})
df_residuals.to_csv('result/residual_analysis.csv', index=False, encoding='utf-8-sig')
print("残差分析数据已保存为 'result/residual_analysis.csv'")

# 图3：残差分布
plt.subplot(2, 2, 3)
plt.hist(residuals, bins=30, alpha=0.7, linewidth=2)
plt.xlabel('残差值', fontweight='bold')
plt.ylabel('频率', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(c) 残差分布', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=20, fontweight='bold')

# 计算并保存直方图数据
counts, bin_edges = np.histogram(residuals, bins=30)
df_residual_dist = pd.DataFrame({
    '残差区间下限': bin_edges[:-1],
    '残差区间上限': bin_edges[1:],
    '频率': counts
})
df_residual_dist.to_csv('result/residual_distribution.csv', index=False, encoding='utf-8-sig')
print("残差分布数据已保存为 'result/residual_distribution.csv'")

# 图4：排序后的实际值与预测值
plt.subplot(2, 2, 4)
sorted_indices = np.argsort(y_test)
sorted_y_test = y_test[sorted_indices]
sorted_y_pred = y_pred[sorted_indices]
plt.plot(sorted_y_test, label='实际值', alpha=0.7, linewidth=2)
plt.plot(sorted_y_pred, label='预测值', alpha=0.7, linewidth=2)
plt.xlabel('样本索引', fontweight='bold')
plt.ylabel('烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.legend()
plt.text(0.5, -0.25, '(d) 排序后的实际值与预测值', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=20, fontweight='bold')

# 保存图4数据
df_sorted = pd.DataFrame({
    '排序后样本索引': range(len(sorted_y_test)),
    '排序后实际值': sorted_y_test,
    '排序后预测值': sorted_y_pred
})
df_sorted.to_csv('result/orted_values.csv', index=False, encoding='utf-8-sig')
print("排序后的实际值与预测值数据已保存为 'result/sorted_values.csv'")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('result/improved_prediction_results.png', dpi=300)
plt.show()

# 12. 保存模型和缩放器
model.save('result/improved_smoke_detection_model.h5')
print("优化模型已保存为 'result/improved_smoke_detection_model.h5'")

import joblib
joblib.dump(scaler, 'result/scaler.pkl')
print("特征缩放器已保存为 'result/scaler.pkl'")
