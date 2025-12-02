import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor  # 导入随机森林回归器
import joblib  # 用于保存随机森林模型

# --------------------------
# 1. 设置中文字体显示（解决图表中文乱码）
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

# --------------------------
# 2. 数据加载与预处理（复用分箱划分逻辑）
# --------------------------
# 读取数据（兼容多种编码）
try:
    df = pd.read_csv('../data/sample.csv', encoding='gbk')
except UnicodeDecodeError:
    try:
        df = pd.read_csv('../data/sample.csv', encoding='latin-1')
    except:
        df = pd.read_csv('../data/sample.csv')

# 拆分特征（X）与标签（y）
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
feature_names = df.columns[:-1].tolist()  # 提取特征名称（用于后续特征重要性分析）

# 特征缩放（随机森林对缩放不敏感，但保留与原代码一致的预处理步骤）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------
# 3. 分箱分层划分数据集（完全复用原逻辑）
# --------------------------
# 自动计算分箱数量（平方根法则+最小5个分箱）
num_bins = int(np.sqrt(len(y)))
if num_bins < 5:
    num_bins = 5

# 对标签进行分箱（将连续标签转为离散分箱，用于分层抽样）
y_bins = pd.cut(y, bins=num_bins, labels=False)

# 打印分箱信息（方便检查数据分布）
print("="*50)
print("数据集分箱信息:")
print(f"总样本数: {len(y)} | 分箱数量: {num_bins}")
bin_counts = pd.Series(y_bins).value_counts().sort_index()
for bin_idx, count in bin_counts.items():
    print(f"分箱 {bin_idx}: {count} 个样本 ({count/len(y)*100:.1f}%)")

# 第一步：划分「训练验证集」与「测试集」（分层抽样，保证标签分布一致）
X_train_val, X_test, y_train_val, y_test, bins_train_val, bins_test = train_test_split(
    X_scaled, y, y_bins,
    test_size=0.1,  # 测试集占10%
    random_state=42,  # 固定随机种子，结果可复现
    stratify=y_bins  # 基于分箱标签分层
)

# 第二步：划分「训练集」与「验证集」（同样分层抽样）
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.111,  # 验证集占总数据的10%（90%*11.1%≈10%）
    random_state=42,
    stratify=bins_train_val  # 基于训练验证集的分箱标签分层
)

# 验证各数据集分箱分布（确保分层有效）
print("\n各数据集分箱分布验证（比例，保留3位小数）:")
train_dist = pd.Series(pd.cut(y_train, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values
val_dist = pd.Series(pd.cut(y_val, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values
test_dist = pd.Series(pd.cut(y_test, bins=num_bins, labels=False)).value_counts(normalize=True).sort_index().round(3).values
print(f"训练集: {train_dist}")
print(f"验证集: {val_dist}")
print(f"测试集: {test_dist}")
print("="*50)

# --------------------------
# 4. 随机森林模型构建与训练
# --------------------------
# 初始化随机森林回归器（关键参数可根据数据调整）
rf_model = RandomForestRegressor(
    n_estimators=200,  # 决策树数量（越多越稳定，需平衡速度）
    max_depth=10,  # 最大树深（防止过拟合）
    min_samples_split=5,  # 节点分裂最小样本数
    min_samples_leaf=2,  # 叶节点最小样本数
    random_state=42,  # 固定随机种子
    n_jobs=-1  # 利用所有CPU核心加速训练
)

# 训练模型（随机森林无需编译，直接fit）
print("\n开始训练随机森林模型...")
rf_model.fit(X_train, y_train)

# 验证集预测与初步评估（可选，用于调整模型参数）
y_val_pred = rf_model.predict(X_val)
val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
val_r2 = r2_score(y_val, y_val_pred)
print(f"验证集评估结果:")
print(f"RMSE: {val_rmse:.4f} | R2: {val_r2:.4f}")

# --------------------------
# 5. 测试集预测与核心指标评价
# --------------------------
# 测试集预测
y_pred = rf_model.predict(X_test)

# 计算核心评价指标（RMSE、MAE、R²，与原代码一致）
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)

# 打印测试集最终结果
print("\n" + "="*50)
print("随机森林模型测试集最终评价:")
print(f"RMSE（均方根误差）: {test_rmse:.4f}")
print(f"MAE（平均绝对误差）: {test_mae:.4f}")
print(f"R2（决定系数）: {test_r2:.4f}")
print("="*50)

# --------------------------
# 6. 结果可视化（4个子图，复用原布局，替换为随机森林结果）
# --------------------------
plt.figure(figsize=(14, 12))  # 画布大小

# 子图1：实际值 vs 预测值（核心对比）
plt.subplot(2, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.7, s=60, color='#2E86AB')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--', linewidth=2)  # 对角线（理想预测）
plt.xlabel('实际烟雾浓度', fontweight='bold')
plt.ylabel('预测烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(a) 实际值与预测值对比', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图2：残差分析（判断误差分布是否随机）
plt.subplot(2, 2, 2)
residuals = y_test - y_pred  # 残差 = 实际值 - 预测值
plt.scatter(y_pred, residuals, alpha=0.7, s=60, color='#A23B72')
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)  # 残差为0的参考线
plt.xlabel('预测值', fontweight='bold')
plt.ylabel('残差', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(b) 残差分析', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图3：残差分布（判断误差是否符合正态分布）
plt.subplot(2, 2, 3)
plt.hist(residuals, bins=30, alpha=0.7, color='#F18F01', linewidth=2, edgecolor='black')
plt.xlabel('残差值', fontweight='bold')
plt.ylabel('频率', fontweight='bold')
plt.tick_params(width=2)
plt.text(0.5, -0.25, '(c) 残差分布', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 子图4：排序后的实际值与预测值（观察趋势拟合度）
plt.subplot(2, 2, 4)
sorted_indices = np.argsort(y_test)  # 按实际值排序
sorted_y_test = y_test[sorted_indices]
sorted_y_pred = y_pred[sorted_indices]
plt.plot(sorted_y_test, label='实际值', alpha=0.8, linewidth=2.5, color='#C73E1D')
plt.plot(sorted_y_pred, label='预测值', alpha=0.8, linewidth=2.5, color='#2E86AB')
plt.xlabel('排序后样本索引', fontweight='bold')
plt.ylabel('烟雾浓度', fontweight='bold')
plt.tick_params(width=2)
plt.legend(loc='best')
plt.text(0.5, -0.25, '(d) 排序后实际值与预测值', ha='center', va='center',
         transform=plt.gca().transAxes, fontsize=16, fontweight='bold')

# 调整布局并保存图片
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 为顶部标题留空间
plt.savefig('compareResult/RF/rf_prediction_results.png', dpi=300, bbox_inches='tight')
plt.show()
print("\n预测结果图表已保存为: compareResult/RF/rf_prediction_results.png")

# --------------------------
# 7. 随机森林专属：特征重要性分析（新增，体现模型可解释性）
# --------------------------
# 提取特征重要性
feature_importance = rf_model.feature_importances_
# 按重要性排序（从大到小）
sorted_idx = np.argsort(feature_importance)[::-1]
sorted_features = [feature_names[i] for i in sorted_idx]
sorted_importance = feature_importance[sorted_idx]

# 可视化特征重要性
plt.figure(figsize=(12, 8))
plt.barh(range(len(sorted_importance)), sorted_importance, color='#2E86AB', alpha=0.8)
plt.yticks(range(len(sorted_importance)), sorted_features, fontsize=12)
plt.xlabel('特征重要性', fontweight='bold', fontsize=16)
plt.title('随机森林模型 - 特征重要性排序', fontweight='bold', fontsize=18, pad=20)
plt.tick_params(width=2)
plt.gca().invert_yaxis()  # 倒序：重要性最高的在顶部
plt.tight_layout()
plt.savefig('compareResult/RF/rf_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()
print("特征重要性图表已保存为: result/rf_feature_importance.png")

# --------------------------
# 8. 结果与模型保存（复用原路径逻辑，新增特征重要性数据）
# --------------------------
# 保存1：实际值-预测值-残差数据（方便后续分析）
result_df = pd.DataFrame({
    '实际烟雾浓度': y_test,
    '预测烟雾浓度': y_pred,
    '残差': residuals
})
result_df.to_csv('compareResult/RF/rf_actual_vs_predicted.csv', index=False, encoding='utf-8-sig')

# 保存2：特征重要性数据（新增，可解释性分析）
importance_df = pd.DataFrame({
    '特征名称': sorted_features,
    '重要性': sorted_importance,
    '重要性排名': range(1, len(sorted_features)+1)
})
importance_df.to_csv('compareResult/RF/rf_feature_importance.csv', index=False, encoding='utf-8-sig')

# 保存3：模型与缩放器（方便后续复用预测）
joblib.dump(rf_model, 'compareResult/RF/rf_smoke_detection_model.pkl')  # 保存随机森林模型
joblib.dump(scaler, 'compareResult/RF/scaler.pkl')  # 保存特征缩放器

# 打印保存信息
print("\n" + "="*50)
print("文件保存完成:")
print("1. 预测结果数据:compareResult/RF/rf_actual_vs_predicted.csv")
print("2. 特征重要性数据: compareResult/RF/rf_feature_importance.csv")
print("3. 随机森林模型: compareResult/RF/rf_smoke_detection_model.pkl")
print("4. 特征缩放器: compareResult/RF/scaler.pkl")
print("="*50)