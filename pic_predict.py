import os
import time
import shutil
from smoke_feature_extract import batch_analyze
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model


# 自定义R²指标（与csv_predict.py保持一致）
def r2_metric(y_true, y_pred):
    SS_res = np.sum(np.square(y_true - y_pred))
    SS_tot = np.sum(np.square(y_true - np.mean(y_true)))
    return 1 - SS_res / (SS_tot + np.finfo(float).eps)


def extract_features_and_predict(base_img_path, smoke_images_dir, model_path, scaler_path,
                                 temp_csv_path="predict_result/temp_features.csv", target_size=(256, 256)):
    """
    提取烟雾图像特征并预测浓度，处理第一列为时间的情况

    参数:
    base_img_path: 基准图像路径
    smoke_images_dir: 烟雾图像文件夹路径
    model_path: 训练好的模型路径
    scaler_path: 特征缩放器路径
    temp_csv_path: 临时保存特征的CSV路径
    target_size: 图像缩放尺寸
    """
    try:
        # 1. 检查输入是否有效
        if not os.path.exists(base_img_path):
            raise FileNotFoundError(f"基准图像不存在: {base_img_path}")

        if not os.path.exists(smoke_images_dir):
            raise FileNotFoundError(f"烟雾图像文件夹不存在: {smoke_images_dir}")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"缩放器文件不存在: {scaler_path}")

        # 2. 提取特征并保存为CSV
        print("开始提取图像特征...")
        start_time = time.time()

        batch_analyze(
            base_img_path,
            smoke_images_dir,
            temp_csv_path,
            target_size=target_size
        )

        print(f"特征提取完成，耗时: {time.time() - start_time:.2f}秒")

        # 3. 加载模型和特征缩放器
        print("加载模型和缩放器...")
        model = load_model(
            model_path,
            custom_objects={'r2_metric': r2_metric}
        )
        scaler = joblib.load(scaler_path)

        # 4. 读取特征数据
        print("读取特征数据...")
        try:
            # 尝试不同编码读取文件
            try:
                new_data = pd.read_csv(temp_csv_path, encoding='gbk')
            except UnicodeDecodeError:
                try:
                    new_data = pd.read_csv(temp_csv_path, encoding='latin-1')
                except:
                    new_data = pd.read_csv(temp_csv_path)
        except Exception as e:
            raise Exception(f"读取特征数据失败: {e}")

        # 5. 数据预处理 - 重点处理第一列是时间的情况
        print("进行数据预处理...")
        try:
            # 提取时间列（第一列）和文件名列（如果存在）
            times = new_data.iloc[:, 0].values  # 第一列是时间

            # 检查是否有文件名列
            if "文件名" in new_data.columns:
                filenames = new_data["文件名"]
                # 排除时间列和文件名列，只保留特征列
                feature_columns = [col for col in new_data.columns if col != "文件名" and col != new_data.columns[0]]
                X_new = new_data[feature_columns].values
            else:
                # 如果没有文件名列，使用索引作为文件名标识
                filenames = [f"图像{i}" for i in range(new_data.shape[0])]
                # 只排除第一列（时间列），从第二列开始为特征
                X_new = new_data.iloc[:, 1:].values

            # 标准化
            X_new_scaled = scaler.transform(X_new)
        except Exception as e:
            raise Exception(f"数据预处理失败: {e}")

        # 6. 进行预测
        print("进行烟雾浓度预测...")
        try:
            predictions = model.predict(X_new_scaled)
            predictions = predictions.flatten()  # 转换为一维数组
        except Exception as e:
            raise Exception(f"预测过程失败: {e}")

        # 7. 处理并显示预测结果，包含时间信息
        result_df = pd.DataFrame({
            "时间": times,
            "文件名": filenames,
            "预测烟雾浓度值": predictions
        })

        print("\n预测结果:")
        print(result_df.to_string(index=False))

        # 保存完整结果
        output_csv = "predict_result/烟雾浓度预测结果.csv"
        result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"\n预测结果已保存至 {output_csv}")

        return result_df

    except Exception as e:
        print(f"处理过程出错: {str(e)}")
        return None
    finally:
        # 可选：删除临时特征文件
        if os.path.exists(temp_csv_path):
            try:
                #os.remove(temp_csv_path)
                print(f"已删除临时文件: {temp_csv_path}")
            except:
                pass


def realtime_monitoring(base_img_path, monitor_dir, model_path, scaler_path,
                        check_interval=10, target_size=(256, 256)):
    """
    实时监控文件夹，对新增的烟雾图像进行浓度预测

    参数:
    base_img_path: 基准图像路径
    monitor_dir: 监控的文件夹路径
    model_path: 训练好的模型路径
    scaler_path: 特征缩放器路径
    check_interval: 检查间隔时间（秒）
    target_size: 图像缩放尺寸
    """
    print(f"开始实时监控文件夹: {monitor_dir}，检查间隔: {check_interval}秒")
    processed_files = set()

    try:
        while True:
            # 获取当前文件夹中的所有图像文件
            image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
            current_files = [
                f for f in os.listdir(monitor_dir)
                if f.lower().endswith(image_extensions) and os.path.isfile(os.path.join(monitor_dir, f))
            ]

            # 找出新增的文件
            new_files = [f for f in current_files if f not in processed_files]

            if new_files:
                print(f"\n发现{len(new_files)}个新图像文件，开始处理...")

                # 为临时处理创建一个子文件夹
                temp_dir = os.path.join(monitor_dir, "temp_process")
                os.makedirs(temp_dir, exist_ok=True)

                # 复制新文件到临时文件夹
                for f in new_files:
                    src = os.path.join(monitor_dir, f)
                    dst = os.path.join(temp_dir, f)
                    shutil.copy2(src, dst)

                # 处理临时文件夹中的新文件
                extract_features_and_predict(
                    base_img_path,
                    temp_dir,
                    model_path,
                    scaler_path,
                    target_size=target_size
                )

                # 标记为已处理
                processed_files.update(new_files)

                # 清理临时文件夹
                shutil.rmtree(temp_dir)

            # 等待下一次检查
            time.sleep(check_interval)

    except KeyboardInterrupt:
        print("\n用户中断监控")
    except Exception as e:
        print(f"监控过程出错: {str(e)}")


if __name__ == "__main__":
    # 配置参数
    BASE_IMAGE_PATH = "predict_result/10_36_40.jpg"  # 替换为你的基准图像路径
    SMOKE_IMAGES_DIR = "data/Camera3/output_frames1"  # 替换为你的烟雾图像文件夹路径
    MODEL_PATH = "result/improved_smoke_detection_model.h5"  # 模型路径
    SCALER_PATH = "result/scaler.pkl"  # 缩放器路径

    # 方法1: 一次性处理文件夹中的所有图像
    extract_features_and_predict(
        base_img_path=BASE_IMAGE_PATH,
        smoke_images_dir=SMOKE_IMAGES_DIR,
        model_path=MODEL_PATH,
        scaler_path=SCALER_PATH
    )

    # 方法2: 实时监控文件夹，处理新增图像
    # realtime_monitoring(
    #     base_img_path=BASE_IMAGE_PATH,
    #     monitor_dir=SMOKE_IMAGES_DIR,
    #     model_path=MODEL_PATH,
    #     scaler_path=SCALER_PATH,
    #     check_interval=10  # 每10秒检查一次
    # )
