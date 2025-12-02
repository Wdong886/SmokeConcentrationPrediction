import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from smoke_feature_extract import compute_base_features, FeatureAnalyzer


# 自定义R²指标（需与train.py中定义完全一致）
def r2_metric(y_true, y_pred):
    SS_res = tf.reduce_sum(tf.square(y_true - y_pred))
    SS_tot = tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true)))
    return 1 - SS_res / (SS_tot + tf.keras.backend.epsilon() * tf.reduce_sum(tf.square(tf.reduce_mean(y_true))))


def predict_smoke_concentration(before_img_path, after_img_path,
                                model_path='result/improved_smoke_detection_model.h5',
                                scaler_path='result/scaler.pkl',
                                feature_names_path='result/feature_names.txt',
                                target_size=(256, 256),
                                print_features=True):
    """修复特征显示问题，统一特征名称匹配逻辑"""
    # 步骤1: 提取烟雾前后图像的特征变化
    print("正在提取基础图像（烟雾前）特征...")
    base_features = compute_base_features(before_img_path, target_size=target_size)

    print("正在分析烟雾后图像特征变化...")
    analyzer = FeatureAnalyzer(base_features, after_img_path, target_size=target_size)
    cmp_results = analyzer.run_all_analyses()
    feature_changes = analyzer.get_feature_changes(cmp_results)

    # 打印实际提取到的所有特征（调试用）
    print("\n[调试信息] 实际提取到的特征：")
    for key, val in feature_changes.items():
        print(f"  {key}: {val:.6f}")

    # 步骤2: 读取训练时的特征名称并整理
    print("\n正在整理特征数据...")
    with open(feature_names_path, 'r', encoding='utf-8') as f:
        feature_names = [line.strip() for line in f.readlines()]

    # 调试：打印训练时的特征名称
    print("\n[调试信息] 训练时的特征名称：")
    for name in feature_names[:5]:  # 只打印前5个，避免过长
        print(f"  {name}")
    if len(feature_names) > 5:
        print(f"  ... 共{len(feature_names)}个特征")

    # 匹配特征（允许模糊匹配，提高兼容性）
    input_features = []
    ordered_feature_dict = {}
    for name in feature_names:
        # 尝试精确匹配
        if name in feature_changes:
            val = feature_changes[name]
            input_features.append(val)
            ordered_feature_dict[name] = val
        else:
            # 尝试模糊匹配（替换特殊字符后匹配）
            name_clean = name.replace(":", "_").replace("变化", "diff").lower()
            matched = False
            for key in feature_changes:
                key_clean = key.replace(":", "_").replace("变化", "diff").lower()
                if name_clean in key_clean or key_clean in name_clean:
                    val = feature_changes[key]
                    input_features.append(val)
                    ordered_feature_dict[name] = val
                    print(f"警告: 特征 '{name}' 未精确匹配，使用相似特征 '{key}' 的值 {val:.6f}")
                    matched = True
                    break
            if not matched:
                input_features.append(0.0)
                ordered_feature_dict[name] = 0.0
                print(f"警告: 特征 '{name}' 无匹配项，使用0填充")

    # 打印特征数据（修复分组逻辑，兼容不同命名格式）
    if print_features:
        print("\n" + "=" * 50)
        print("计算出的图像特征差异数据（烟雾后 - 烟雾前）：")
        print("=" * 50)

        # 调整分组关键词，兼容中文特征名
        groups = {
            "颜色特征": ["颜色", "r:", "g:", "b:", "rgb", "h:", "s:", "v:"],
            "亮度与对比度": ["亮度", "对比度", "brightness", "contrast"],
            "纹理特征": ["纹理", "texture", "熵", "能量", "lbp"],
            "边缘特征": ["边缘", "edge", "轮廓", "gradient"],
            "区域特征": ["区域", "面积", "region", "compactness"],
            "频率域特征": ["频率", "frequency", "fft"],
            "直方图特征": ["直方图", "hist", "峰值", "熵"]
        }

        # 按组打印特征
        for group_name, keywords in groups.items():
            print(f"\n[{group_name}差异]")
            group_features = []
            for name, val in ordered_feature_dict.items():
                # 检查特征名是否包含任何组关键词
                if any(keyword in name.lower() for keyword in keywords):
                    group_features.append((name, val))

            if group_features:
                for name, val in group_features:
                    print(f"  {name}: {val:.6f}")
            else:
                print("  无匹配特征")

        print("\n" + "=" * 50)

    # 步骤3: 加载模型和预处理工具
    print("正在加载模型和特征缩放器...")
    model = load_model(model_path, custom_objects={"r2_metric": r2_metric})
    scaler = joblib.load(scaler_path)

    # 步骤4: 特征预处理并预测
    input_array = np.array(input_features).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    print("正在预测烟雾浓度...")
    predicted_concentration = model.predict(input_scaled)[0][0]

    return predicted_concentration, ordered_feature_dict



if __name__ == "__main__":
    # 配置图像路径（替换为实际路径）
    BEFORE_IMAGE = "predict_result/10_36_40.jpg"  # 烟雾前图像
    AFTER_IMAGE = "data/Camera5/output_frames1/10_46_16.jpg"  # 烟雾后图像

    # 预测烟雾浓度并获取特征数据
    try:
        concentration, features = predict_smoke_concentration(
            BEFORE_IMAGE,
            AFTER_IMAGE,
            print_features=True  # 确保打印特征数据
        )
        print(f"\n===== 预测结果 =====")
        print(f"烟雾浓度预测值: {concentration:.4f}")
        print("====================")

        # 可选：将特征数据保存为CSV文件
        import pandas as pd

        features_df = pd.DataFrame(list(features.items()), columns=['特征名称', '特征值'])
        features_df.to_csv('predict_result/smoke_features.csv', index=False, encoding='utf-8-sig')
        print(f"\n特征数据已保存至: predict_result/smoke_features.csv")
    except Exception as e:
        print(f"预测失败: {str(e)}")

