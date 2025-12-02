import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb  # 导入XGBoost回归器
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

# 创建XGBoost结果目录（不存在则自动创建，避免保存报错）
result_dir = 'compareResult/XGBoost'
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

# --------------------------
# 2. 数据加载与预处理（完全复用分箱划分逻辑）
# --------------------------
# 读取数据（兼容多编码）
try:
    df = pd.read_csv('../data/sample.csv', encoding='gbk')
except UnicodeDecodeError:
    try:
        df = pd.read_csv('../data/sample.csv', encoding='latin-1')
    except:
        df = pd.read_csv('../data/sample.csv')

# 拆分特征（X）、标签（y）与特征名称（用于重要性分析）
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
feature_names = df.columns[:-1].tolist()

# 特征缩放（XGBoost对缩放不敏感，但保留与原流程一致的预处理）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------
# 3. 分箱分层划分数据集（与随机森林代码完全一致）
# --------------------------
# 自动计算分箱数量（平方根法则+最小5箱）
num_bins = int(np.sqrt(len(y)))
if num_bins < 5:
    num_bins = 5

# 标签分箱（连续转离散，用于分层抽样）
y_bins = pd.cut(y, bins=num_bins, labels=False)

# 打印分箱信息
print("="*50)
print("数据集分箱信息:")
print(f"总样本数: {len(y)} | 分箱数量: {num_bins}")
bin_counts = pd.Series(y_bins).value_counts().sort_index()
for bin_idx, count in bin_counts.items():
    print(f"分箱 {bin_idx}: {count} 个样本 ({count/len(y)*100:.1f}%)")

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
train_dist = pd.Series(pd.cut(y_train, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values
val_dist = pd.Series(pd.cut(y_val, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values
test_dist = pd.Series(pd.cut(y_test, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values
print(f"训练集: {train_dist}")
print(f"验证集: {val_dist}")
print(f"测试集: {test_dist}")
print("="*50)

# --------------------------
# 4. XGBoost模型构建与训练（含早停优化）
# --------------------------
# 初始化XGBoost回归器（关键参数适配回归任务）
xgb_model = xgb.XGBRegressor(
    n_estimators=300,  # 基学习器数量（略多于随机森林，适配梯度提升）
    max_depth=8,        # 最大树深（控制复杂度，避免过拟合）
    learning_rate=0.05, # 学习率（步长，小步长需配合多树）
    min_child_weight=3, # 叶节点最小样本权重（防止过拟合）
    subsample=0.8,      # 样本采样比例（随机采样提升泛化）
    colsample_bytree=0.8, # 特征采样比例
    objective='reg:squarederror', # 回归任务损失函数（平方误差）
    random_state=42,
    n_jobs=-1           # 多CPU加速
)

# 训练模型（加入早停机制：用验证集监控，避免无效迭代）
print("\n开始训练XGBoost模型（含早停优化）...")
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],  # 验证集用于早停判断
    eval_metric='rmse',         # 监控指标：RMSE
    early_stopping_rounds=20,   # 连续20轮无提升则停止
    verbose=10                  # 每10轮打印一次训练日志
)

# 验证集初步评估
y_val_pred = xgb_model.predict(X_val, ntree_limit=xgb_model.best_ntree_limit)  # 用最优树数量预测
val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
val_r2 = r2_score(y_val, y_val_pred)
print(f"\n验证集评估结果（最优树数量：{xgb_model.best_ntree_limit}）:")
print(f"RMSE: {val_rmse:.4f} | R2: {val_r2:.4f}")

# --------------------------
# 5. 测试集预测与核心指标评价（与随机森林指标一致）
# --------------------------
# 测试集预测（用早停得到的最优树数量）
y_pred = xgb_model.predict(X_test, ntree_limit=xgb_model.best_ntree_limit)

# 计算核心评价指标（RMSE、MAE、R²，确保与随机森林可比）
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)

# 打印测试集结果
print("\n" + "="*50)
print("XGBoost模型测试集最终评价:")
print(f"RMSE（均方根误差）: {test_rmse:.4f}")
print(f"MAE（平均绝对误差）: {test_mae:.4f}")
print(f"R2（决定系数）: {test_r2:.4f}")
print("="*50)

# --------------------------
# 6. 结果可视化（4个子图，风格与随机森林统一）
# --------------------------
plt.figure(figsize=(14, 12))

# 子图1：实际值 vs 预测值
plt.subplot(2, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.7, s=60, color='#E74C3C')  # 红色系区分XGBoost
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--', linewidth=2)
plt.xlabel('实际烟雾浓度', fontweight='bold')
plt.ylabel('预测烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(a) 实际值与预测值对比', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图2：残差分析
plt.subplot(2, 2, 2)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.7, s=60, color='#8E44AD')  # 紫色系区分
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('预测值', fontweight='bold')
plt.ylabel('残差', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(b) 残差分析', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图3：残差分布
plt.subplot(2, 2, 3)
plt.hist(residuals, bins=30, alpha=0.7, color='#F39C12', linewidth=2, edgecolor='black')  # 橙色系区分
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
plt.plot(sorted_y_test, label='实际值', alpha=0.8, linewidth=2.5, color='#27AE60')  # 绿色系区分
plt.plot(sorted_y_pred, label='预测值', alpha=0.8, linewidth=2.5, color='#E74C3C')
plt.xlabel('排序后样本索引', fontweight='bold')
plt.ylabel('烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.legend(loc='best')
plt.text(0.5, -0.25, '(d) 排序后实际值与预测值', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 保存图表到指定目录
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{result_dir}/xgb_prediction_results.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"\n预测结果图表已保存为: {result_dir}/xgb_prediction_results.png")

# --------------------------
# 7. XGBoost特征重要性分析（与随机森林格式一致）
# --------------------------
# 提取特征重要性（XGBoost自带属性）
feature_importance = xgb_model.feature_importances_
# 按重要性降序排序
sorted_idx = np.argsort(feature_importance)[::-1]
sorted_features = [feature_names[i] for i in sorted_idx]
sorted_importance = feature_importance[sorted_idx]

# 可视化特征重要性
plt.figure(figsize=(12, 8))
plt.barh(range(len(sorted_importance)), sorted_importance, color='#E74C3C', alpha=0.8)
plt.yticks(range(len(sorted_importance)), sorted_features, fontsize=12)
plt.xlabel('特征重要性', fontweight='bold', fontsize=16)
plt.title('XGBoost模型 - 特征重要性排序', fontweight='bold', fontsize=18, pad=20)
plt.tick_params(width=2)
plt.gca().invert_yaxis()  # 重要性最高的在顶部
plt.tight_layout()
plt.savefig(f'{result_dir}/xgb_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"特征重要性图表已保存为: {result_dir}/xgb_feature_importance.png")

# --------------------------
# 8. 结果与模型保存（所有文件存入compareResult/XGBoost）
# --------------------------
# 保存1：实际值-预测值-残差数据
result_df = pd.DataFrame({
    '实际烟雾浓度': y_test,
    '预测烟雾浓度': y_pred,
    '残差': residuals
})
result_df.to_csv(f'{result_dir}/xgb_actual_vs_predicted.csv', index=False, encoding='utf-8-sig')

# 保存2：特征重要性数据
importance_df = pd.DataFrame({
    '特征名称': sorted_features,
    '重要性': sorted_importance,
    '重要性排名': range(1, len(sorted_features)+1)
})
importance_df.to_csv(f'{result_dir}/xgb_feature_importance.csv', index=False, encoding='utf-8-sig')

# 保存3：XGBoost模型与特征缩放器
joblib.dump(xgb_model, f'{result_dir}/xgb_smoke_detection_model.pkl')
joblib.dump(scaler, f'{result_dir}/xgb_scaler.pkl')

# 打印保存信息
print("\n" + "="*50)
print("XGBoost文件保存完成:")
print(f"1. 预测结果数据: {result_dir}/xgb_actual_vs_predicted.csv")
print(f"2. 特征重要性数据: {result_dir}/xgb_feature_importance.csv")
print(f"3. XGBoost模型: {result_dir}/xgb_smoke_detection_model.pkl")
print(f"4. 特征缩放器: {result_dir}/xgb_scaler.pkl")
print("="*50)