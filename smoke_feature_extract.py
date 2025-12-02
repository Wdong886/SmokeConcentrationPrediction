import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
from skimage.feature import greycomatrix, greycoprops, local_binary_pattern
from scipy.fftpack import fft2, fftshift
from concurrent.futures import ProcessPoolExecutor, as_completed
from numba import njit

# 设置Matplotlib支持中文显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class FeatureAnalyzer:
    def __init__(self, base_features, compare_img_path, target_size=(256, 256)):
        """初始化分析器，使用预计算的基础特征和待比较图像"""
        self.base_features = base_features
        self.target_size = target_size

        # 加载并处理待比较图像
        self.compare_img = cv2.imread(compare_img_path)
        if self.compare_img is None:
            raise ValueError(f"无法读取待比较图像: {compare_img_path}")

        # 调整图像大小以提高效率
        self.compare_img = cv2.resize(self.compare_img, target_size)

        # 转换为RGB格式（OpenCV默认BGR）
        self.compare_img_rgb = cv2.cvtColor(self.compare_img, cv2.COLOR_BGR2RGB)

        # 转换为灰度图
        self.compare_gray = cv2.cvtColor(self.compare_img, cv2.COLOR_BGR2GRAY)

        # 转换为HSV格式
        self.compare_hsv = cv2.cvtColor(self.compare_img, cv2.COLOR_BGR2HSV)

        # 提取差异区域（基于简单阈值法）
        self.compare_mask = self._extract_region()

    def _extract_region(self):
        """提取待比较图像中可能的差异区域掩码"""
        # 基于HSV的低饱和度和特定亮度范围检测
        lower = np.array([0, 0, 50])
        upper = np.array([180, 50, 200])
        mask = cv2.inRange(self.compare_hsv, lower, upper)

        # 形态学操作去除噪声
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def analyze_color_features(self):
        """分析颜色与色彩分布特征"""
        # 计算RGB通道均值和标准差
        cmp_r_mean, cmp_g_mean, cmp_b_mean = cv2.mean(self.compare_img_rgb)[:3]

        cmp_r_std = np.std(self.compare_img_rgb[:, :, 0])
        cmp_g_std = np.std(self.compare_img_rgb[:, :, 1])
        cmp_b_std = np.std(self.compare_img_rgb[:, :, 2])

        # 计算HSV特征
        cmp_s_mean = np.mean(self.compare_hsv[:, :, 1])
        cmp_h_range = np.max(self.compare_hsv[:, :, 0]) - np.min(self.compare_hsv[:, :, 0])

        return {
            "rgb_means": (cmp_r_mean, cmp_g_mean, cmp_b_mean),
            "rgb_stds": (cmp_r_std, cmp_g_std, cmp_b_std),
            "s_mean": cmp_s_mean,
            "h_range": cmp_h_range
        }

    def analyze_brightness_contrast(self):
        """分析亮度与对比度特征"""
        # 亮度均值
        cmp_brightness_mean = np.mean(self.compare_gray)

        # 亮度方差
        cmp_brightness_var = np.var(self.compare_gray)

        # 对比度
        cmp_max = np.max(self.compare_gray)
        cmp_min = np.min(self.compare_gray)
        cmp_contrast = (cmp_max - cmp_min) / (cmp_max + cmp_min + 1e-8)

        return {
            "brightness_mean": cmp_brightness_mean,
            "brightness_var": cmp_brightness_var,
            "contrast": cmp_contrast
        }

    def analyze_texture_features(self):
        """分析纹理特征"""
        # 限制灰度级以加速计算
        cmp_gray_down = (self.compare_gray / 32).astype(np.uint8)  # 0-7

        # 计算灰度共生矩阵 (GLCM)
        distances = [1]
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
        cmp_glcm = greycomatrix(cmp_gray_down, distances, angles, 8, symmetric=True, normed=True)

        # 提取GLCM特征
        def get_glcm_features(glcm):
            energy = np.mean(greycoprops(glcm, 'energy'))
            contrast = np.mean(greycoprops(glcm, 'contrast'))

            # 计算熵
            glcm_sum = np.sum(glcm, axis=(2, 3), keepdims=True)
            glcm_sum_safe = np.where(glcm_sum == 0, 1, glcm_sum)
            glcm_norm = glcm / glcm_sum_safe
            entropy = -np.sum(glcm_norm * np.log2(glcm_norm + 1e-10), axis=(2, 3)).mean()

            return {
                "energy": energy,
                "entropy": entropy,
                "contrast": contrast
            }

        # 计算LBP均匀模式占比
        def lbp_uniform_ratio(img):
            lbp = self._lbp(img)
            uniform_patterns = self._count_uniform_patterns(lbp)
            total = lbp.size
            return uniform_patterns / total if total > 0 else 0

        return {
            **get_glcm_features(cmp_glcm),
            "lbp_uniform_ratio": lbp_uniform_ratio(self.compare_gray)
        }

    def _lbp(self, img):
        """计算局部二值模式 (LBP)，使用skimage优化实现"""
        return local_binary_pattern(img, P=8, R=1, method='uniform').astype(np.uint8)

    def _count_uniform_patterns(self, lbp):
        """计算LBP均匀模式的数量"""
        # 均匀模式的数量 = 总像素 - 非均匀模式像素（skimage中用P+1标记）
        return np.sum(lbp != 9)  # P=8时，非均匀模式为9

    def analyze_edge_features(self):
        """分析边缘与轮廓特征"""
        # Canny边缘检测
        cmp_edges = cv2.Canny(self.compare_gray, 50, 150)

        # 确保边缘图像与原始灰度图尺寸一致
        if cmp_edges.shape != self.compare_gray.shape:
            cmp_edges = cv2.resize(cmp_edges, (self.compare_gray.shape[1], self.compare_gray.shape[0]))

        # 边缘像素数量
        cmp_edge_count = np.sum(cmp_edges > 0)

        # 计算梯度
        cmp_grad_x = cv2.Sobel(self.compare_gray, cv2.CV_64F, 1, 0, ksize=3)
        cmp_grad_y = cv2.Sobel(self.compare_gray, cv2.CV_64F, 0, 1, ksize=3)
        cmp_grad_mag = np.sqrt(cmp_grad_x ** 2 + cmp_grad_y ** 2)

        # 提取有效梯度
        cmp_valid_grad = cmp_grad_mag[cmp_edges > 0]

        # 边缘平均梯度
        cmp_edge_grad = np.mean(cmp_valid_grad) if len(cmp_valid_grad) > 0 else 0

        # 计算边缘连续性（平均轮廓长度）
        def average_contour_length(edges):
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return 0
            lengths = [cv2.arcLength(cnt, closed=False) for cnt in contours]
            return np.mean(lengths)

        cmp_contour_len = average_contour_length(cmp_edges)

        return {
            "edge_count": cmp_edge_count,
            "edge_avg_gradient": cmp_edge_grad,
            "avg_contour_length": cmp_contour_len
        }

    def analyze_region_features(self):
        """分析区域与形态特征"""
        # 差异区域面积
        cmp_area = np.sum(self.compare_mask > 0)

        # 计算紧凑度
        def calculate_compactness(mask):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return 0
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, closed=True)
            if perimeter == 0:
                return 0
            return (4 * np.pi * area) / (perimeter ** 2)

        cmp_compactness = calculate_compactness(self.compare_mask)

        # 边界模糊度（梯度标准差）
        def boundary_blurriness(img, mask):
            edges = cv2.Canny(mask, 50, 150)
            if np.sum(edges) == 0:
                return 0
            if edges.shape != img.shape:
                edges = cv2.resize(edges, (img.shape[1], img.shape[0]))
            grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
            boundary_grad = grad_mag[edges > 0]
            return np.std(boundary_grad) if len(boundary_grad) > 0 else 0

        cmp_boundary_blur = boundary_blurriness(self.compare_gray, self.compare_mask)

        return {
            "area": cmp_area,
            "compactness": cmp_compactness,
            "boundary_blurriness": cmp_boundary_blur
        }

    def analyze_frequency_gradient(self):
        """分析频域与梯度特征"""

        # 傅里叶变换计算高频能量占比
        def high_freq_ratio(img):
            f = fft2(img)
            fshift = fftshift(f)
            magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
            rows, cols = img.shape
            crow, ccol = rows // 2, cols // 2
            r = min(rows, cols) // 8  # 低频区域半径
            center = [crow, ccol]
            x, y = np.ogrid[:rows, :cols]
            mask_area = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= r * r
            mask = np.ones((rows, cols), np.uint8)
            mask[mask_area] = 0  # 低频区域设为0
            total_energy = np.sum(magnitude_spectrum)
            high_freq_energy = np.sum(magnitude_spectrum * mask)
            return high_freq_energy / total_energy if total_energy > 0 else 0

        cmp_high_freq = high_freq_ratio(self.compare_gray)

        # 梯度幅值均值
        cmp_grad_x = cv2.Sobel(self.compare_gray, cv2.CV_64F, 1, 0, ksize=3)
        cmp_grad_y = cv2.Sobel(self.compare_gray, cv2.CV_64F, 0, 1, ksize=3)
        cmp_grad_mag = np.sqrt(cmp_grad_x ** 2 + cmp_grad_y ** 2)
        cmp_grad_mean = np.mean(cmp_grad_mag)

        # 梯度方向熵
        cmp_dir_entropy = gradient_direction_entropy(cmp_grad_x, cmp_grad_y)

        return {
            "high_freq_ratio": cmp_high_freq,
            "grad_mean": cmp_grad_mean,
            "dir_entropy": cmp_dir_entropy
        }

    def analyze_histogram_features(self):
        """分析直方图与统计特征"""

        # 计算灰度直方图特征
        def get_histogram_features(img):
            hist = cv2.calcHist([img], [0], None, [256], [0, 256])
            hist = hist.flatten() / np.sum(hist) if np.sum(hist) > 0 else hist
            # 计算峰值数量
            peaks = 0
            for i in range(1, 255):
                if hist[i] > hist[i - 1] and hist[i] > hist[i + 1] and hist[i] > 0.01:
                    peaks += 1
            # 主峰位置
            main_peak = np.argmax(hist)
            # 直方图熵
            entropy = -np.sum(hist * np.log2(hist + 1e-8))
            return peaks, main_peak, entropy

        cmp_peaks, cmp_peak_pos, cmp_hist_entropy = get_histogram_features(self.compare_gray)

        # 峰值偏移量
        peak_shift = cmp_peak_pos - self.base_features["histogram"]["main_peak_pos"]

        return {
            "peak_count": cmp_peaks,
            "main_peak_pos": cmp_peak_pos,
            "hist_entropy": cmp_hist_entropy,
            "peak_shift": peak_shift
        }

    def run_all_analyses(self):
        """运行所有分析并返回结果"""
        return {
            "color": self.analyze_color_features(),
            "brightness_contrast": self.analyze_brightness_contrast(),
            "texture": self.analyze_texture_features(),
            "edge": self.analyze_edge_features(),
            "region": self.analyze_region_features(),
            "frequency": self.analyze_frequency_gradient(),
            "histogram": self.analyze_histogram_features()
        }

    def get_feature_changes(self, cmp_results):
        """提取所有特征的变化量（待比较图像 - 基础图像）"""
        changes = {}

        # 1. 颜色特征变化
        color = self.base_features["color"]
        cmp_color = cmp_results["color"]
        changes["R_mean变化"] = cmp_color["rgb_means"][0] - color["rgb_means"][0]
        changes["G_mean变化"] = cmp_color["rgb_means"][1] - color["rgb_means"][1]
        changes["B_mean变化"] = cmp_color["rgb_means"][2] - color["rgb_means"][2]
        changes["R_std变化"] = cmp_color["rgb_stds"][0] - color["rgb_stds"][0]
        changes["G_std变化"] = cmp_color["rgb_stds"][1] - color["rgb_stds"][1]
        changes["B_std变化"] = cmp_color["rgb_stds"][2] - color["rgb_stds"][2]
        changes["饱和度均值变化"] = cmp_color["s_mean"] - color["s_mean"]
        changes["色相范围变化"] = cmp_color["h_range"] - color["h_range"]

        # 2. 亮度对比度变化
        bc = self.base_features["brightness_contrast"]
        cmp_bc = cmp_results["brightness_contrast"]
        changes["亮度均值变化"] = cmp_bc["brightness_mean"] - bc["brightness_mean"]
        changes["亮度方差变化"] = cmp_bc["brightness_var"] - bc["brightness_var"]
        changes["对比度变化"] = cmp_bc["contrast"] - bc["contrast"]

        # 3. 纹理特征变化
        texture = self.base_features["texture"]
        cmp_texture = cmp_results["texture"]
        changes["GLCM能量变化"] = cmp_texture["energy"] - texture["energy"]
        changes["GLCM熵变化"] = cmp_texture["entropy"] - texture["entropy"]
        changes["GLCM对比度变化"] = cmp_texture["contrast"] - texture["contrast"]
        changes["LBP均匀模式占比变化"] = cmp_texture["lbp_uniform_ratio"] - texture["lbp_uniform_ratio"]

        # 4. 边缘特征变化
        edge = self.base_features["edge"]
        cmp_edge = cmp_results["edge"]
        changes["边缘像素数量变化"] = cmp_edge["edge_count"] - edge["edge_count"]
        changes["边缘平均梯度变化"] = cmp_edge["edge_avg_gradient"] - edge["edge_avg_gradient"]
        changes["平均轮廓长度变化"] = cmp_edge["avg_contour_length"] - edge["avg_contour_length"]

        # 5. 区域特征变化
        region = self.base_features["region"]
        cmp_region = cmp_results["region"]
        changes["区域面积变化"] = cmp_region["area"] - region["area"]
        changes["紧凑度变化"] = cmp_region["compactness"] - region["compactness"]
        changes["边界模糊度变化"] = cmp_region["boundary_blurriness"] - region["boundary_blurriness"]

        # 6. 频域梯度变化
        freq = self.base_features["frequency"]
        cmp_freq = cmp_results["frequency"]
        changes["高频能量占比变化"] = cmp_freq["high_freq_ratio"] - freq["high_freq_ratio"]
        changes["梯度均值变化"] = cmp_freq["grad_mean"] - freq["grad_mean"]
        changes["梯度方向熵变化"] = cmp_freq["dir_entropy"] - freq["dir_entropy"]

        # 7. 直方图特征变化
        hist = self.base_features["histogram"]
        cmp_hist = cmp_results["histogram"]
        changes["直方图峰值数量变化"] = cmp_hist["peak_count"] - hist["peak_count"]
        changes["主峰位置变化"] = cmp_hist["main_peak_pos"] - hist["main_peak_pos"]
        changes["直方图熵变化"] = cmp_hist["hist_entropy"] - hist["hist_entropy"]
        changes["峰值偏移量"] = cmp_hist["peak_shift"]  # 已为差值

        return changes


def compute_base_features(base_img_path, target_size=(256, 256)):
    """预计算基础图像的所有特征，只执行一次"""
    base_img = cv2.imread(base_img_path)
    if base_img is None:
        raise ValueError(f"无法读取基础图像: {base_img_path}")

    # 调整图像大小
    base_img = cv2.resize(base_img, target_size)

    # 转换为各种格式
    base_img_rgb = cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB)
    base_gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
    base_hsv = cv2.cvtColor(base_img, cv2.COLOR_BGR2HSV)

    # 提取差异区域掩码
    lower = np.array([0, 0, 50])
    upper = np.array([180, 50, 200])
    base_mask = cv2.inRange(base_hsv, lower, upper)
    kernel = np.ones((5, 5), np.uint8)
    base_mask = cv2.morphologyEx(base_mask, cv2.MORPH_CLOSE, kernel)
    base_mask = cv2.morphologyEx(base_mask, cv2.MORPH_OPEN, kernel)

    # 1. 颜色特征
    r_mean, g_mean, b_mean = cv2.mean(base_img_rgb)[:3]
    r_std = np.std(base_img_rgb[:, :, 0])
    g_std = np.std(base_img_rgb[:, :, 1])
    b_std = np.std(base_img_rgb[:, :, 2])
    s_mean = np.mean(base_hsv[:, :, 1])
    h_range = np.max(base_hsv[:, :, 0]) - np.min(base_hsv[:, :, 0])

    color_features = {
        "rgb_means": (r_mean, g_mean, b_mean),
        "rgb_stds": (r_std, g_std, b_std),
        "s_mean": s_mean,
        "h_range": h_range
    }

    # 2. 亮度对比度特征
    brightness_mean = np.mean(base_gray)
    brightness_var = np.var(base_gray)
    max_val = np.max(base_gray)
    min_val = np.min(base_gray)
    contrast = (max_val - min_val) / (max_val + min_val + 1e-8)

    bc_features = {
        "brightness_mean": brightness_mean,
        "brightness_var": brightness_var,
        "contrast": contrast
    }

    # 3. 纹理特征
    gray_down = (base_gray / 32).astype(np.uint8)
    distances = [1]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = greycomatrix(gray_down, distances, angles, 8, symmetric=True, normed=True)

    def get_glcm_features(glcm_mat):
        energy = np.mean(greycoprops(glcm_mat, 'energy'))
        contrast = np.mean(greycoprops(glcm_mat, 'contrast'))
        glcm_sum = np.sum(glcm_mat, axis=(2, 3), keepdims=True)
        glcm_sum_safe = np.where(glcm_sum == 0, 1, glcm_sum)
        glcm_norm = glcm_mat / glcm_sum_safe
        entropy = -np.sum(glcm_norm * np.log2(glcm_norm + 1e-10), axis=(2, 3)).mean()
        return energy, entropy, contrast

    energy, entropy, contrast = get_glcm_features(glcm)

    # LBP特征
    lbp = local_binary_pattern(base_gray, P=8, R=1, method='uniform').astype(np.uint8)
    lbp_uniform_ratio = np.sum(lbp != 9) / lbp.size if lbp.size > 0 else 0

    texture_features = {
        "energy": energy,
        "entropy": entropy,
        "contrast": contrast,
        "lbp_uniform_ratio": lbp_uniform_ratio
    }

    # 4. 边缘特征
    edges = cv2.Canny(base_gray, 50, 150)
    if edges.shape != base_gray.shape:
        edges = cv2.resize(edges, (base_gray.shape[1], base_gray.shape[0]))
    edge_count = np.sum(edges > 0)

    grad_x = cv2.Sobel(base_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(base_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    valid_grad = grad_mag[edges > 0]
    edge_grad = np.mean(valid_grad) if len(valid_grad) > 0 else 0

    def average_contour_length(edge_img):
        contours, _ = cv2.findContours(edge_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0
        lengths = [cv2.arcLength(cnt, closed=False) for cnt in contours]
        return np.mean(lengths)

    contour_len = average_contour_length(edges)

    edge_features = {
        "edge_count": edge_count,
        "edge_avg_gradient": edge_grad,
        "avg_contour_length": contour_len
    }

    # 5. 区域特征
    def calculate_compactness(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, closed=True)
        if perimeter == 0:
            return 0
        return (4 * np.pi * area) / (perimeter ** 2)

    def boundary_blurriness(img, mask):
        edges = cv2.Canny(mask, 50, 150)
        if np.sum(edges) == 0:
            return 0
        if edges.shape != img.shape:
            edges = cv2.resize(edges, (img.shape[1], img.shape[0]))
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
        boundary_grad = grad_mag[edges > 0]
        return np.std(boundary_grad) if len(boundary_grad) > 0 else 0

    area = np.sum(base_mask > 0)
    compactness = calculate_compactness(base_mask)
    boundary_blur = boundary_blurriness(base_gray, base_mask)

    region_features = {
        "area": area,
        "compactness": compactness,
        "boundary_blurriness": boundary_blur
    }

    # 6. 频域梯度特征
    def high_freq_ratio(img):
        f = fft2(img)
        fshift = fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
        rows, cols = img.shape
        crow, ccol = rows // 2, cols // 2
        r = min(rows, cols) // 8
        center = [crow, ccol]
        x, y = np.ogrid[:rows, :cols]
        mask_area = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= r * r
        mask = np.ones((rows, cols), np.uint8)
        mask[mask_area] = 0
        total_energy = np.sum(magnitude_spectrum)
        high_freq_energy = np.sum(magnitude_spectrum * mask)
        return high_freq_energy / total_energy if total_energy > 0 else 0

    high_freq = high_freq_ratio(base_gray)
    grad_x = cv2.Sobel(base_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(base_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    grad_mean = np.mean(grad_mag)
    dir_entropy = gradient_direction_entropy(grad_x, grad_y)

    frequency_features = {
        "high_freq_ratio": high_freq,
        "grad_mean": grad_mean,
        "dir_entropy": dir_entropy
    }

    # 7. 直方图特征
    def get_histogram_features(img):
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist = hist.flatten() / np.sum(hist) if np.sum(hist) > 0 else hist
        peaks = 0
        for i in range(1, 255):
            if hist[i] > hist[i - 1] and hist[i] > hist[i + 1] and hist[i] > 0.01:
                peaks += 1
        main_peak = np.argmax(hist)
        entropy = -np.sum(hist * np.log2(hist + 1e-8))
        return peaks, main_peak, entropy

    peaks, peak_pos, hist_entropy = get_histogram_features(base_gray)

    histogram_features = {
        "peak_count": peaks,
        "main_peak_pos": peak_pos,
        "hist_entropy": hist_entropy
    }

    return {
        "color": color_features,
        "brightness_contrast": bc_features,
        "texture": texture_features,
        "edge": edge_features,
        "region": region_features,
        "frequency": frequency_features,
        "histogram": histogram_features
    }


@njit
def gradient_direction_entropy(grad_x, grad_y):
    """使用numba加速梯度方向熵计算，修复类型不匹配问题"""
    angles = np.arctan2(grad_y, grad_x) * (180 / np.pi)
    angles = (angles + 360) % 360
    # 确保直方图为浮点类型
    hist, _ = np.histogram(angles, bins=36, range=(0, 360))
    hist = hist.astype(np.float64)  # 转换为浮点型
    hist_sum = np.sum(hist)
    if hist_sum > 0:
        hist = hist / hist_sum
    return -np.sum(hist * np.log2(hist + 1e-8))


def process_single_image(base_features, compare_img_path, target_size):
    """处理单张待比较图像，返回特征变化"""
    analyzer = FeatureAnalyzer(base_features, compare_img_path, target_size)
    cmp_results = analyzer.run_all_analyses()
    return analyzer.get_feature_changes(cmp_results)


def batch_analyze(base_img_path, compare_dir, output_csv, target_size=(256, 256), max_workers=None):
    """
    批量分析文件夹中所有图像与基础图像的特征差异，并写入CSV，使用并行处理

    参数:
    base_img_path: 基础图像路径
    compare_dir: 存放待比较图像的文件夹
    output_csv: 输出CSV文件路径
    target_size: 图像缩放尺寸，默认(256, 256)
    max_workers: 最大进程数，默认使用所有可用CPU核心
    """
    # 检查基础图像是否存在
    if not os.path.exists(base_img_path):
        raise FileNotFoundError(f"基础图像不存在: {base_img_path}")

    # 预计算基础图像特征（只计算一次）
    print("正在预计算基础图像特征...")
    base_features = compute_base_features(base_img_path, target_size)

    # 获取文件夹中所有图像文件
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    compare_files = [
        f for f in os.listdir(compare_dir)
        if f.lower().endswith(image_extensions) and os.path.isfile(os.path.join(compare_dir, f))
    ]

    if not compare_files:
        raise ValueError(f"文件夹 {compare_dir} 中未找到图像文件")

    # 准备CSV数据（表头 + 内容）
    all_changes = []
    # 处理第一个文件获取表头
    first_file = compare_files[0]
    first_path = os.path.join(compare_dir, first_file)
    try:
        print(f"正在处理第一个文件以确定特征列表: {first_file}")
        sample_changes = process_single_image(base_features, first_path, target_size)
        # 表头：文件名 + 所有特征变化名称
        headers = ["文件名"] + list(sample_changes.keys())
        all_changes.append(headers)
        all_changes.append([first_file] + list(sample_changes.values()))
    except Exception as e:
        print(f"处理第一个文件 {first_file} 时出错: {e}，跳过该文件")
        compare_files.pop(0)  # 移除第一个文件

    if not compare_files:
        print("没有可处理的图像文件")
        return

    # 并行处理所有待比较图像
    print(f"发现 {len(compare_files)} 个待处理图像，开始并行处理...")
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = {
            executor.submit(
                process_single_image,
                base_features,
                os.path.join(compare_dir, f),
                target_size
            ): f for f in compare_files
        }

        # 收集结果
        for future in as_completed(futures):
            filename = futures[future]
            try:
                changes = future.result()
                all_changes.append([filename] + list(changes.values()))
                print(f"已完成: {filename}")
            except Exception as e:
                print(f"处理 {filename} 时出错: {e}，跳过该文件")
                continue

    # 写入CSV文件
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(all_changes)
    print(f"所有分析完成，结果已保存至: {output_csv}")


if __name__ == "__main__":
    # --------------------------
    # 在这里设置参数
    # --------------------------
    base_image_path = "data/Camera5/output_frames3/15_09_13.jpg"  # 基础图像路径
    compare_images_dir = "data/Camera5/output_frames3"  # 待比较图像文件夹
    output_csv_path = "data/Camera5/feature_changes3.csv"  # 输出CSV路径
    target_size = (256, 256)  # 图像缩放尺寸，可根据需要调整
    max_workers = None  # 最大进程数，None表示使用所有可用核心

    try:
        batch_analyze(
            base_image_path,
            compare_images_dir,
            output_csv_path,
            target_size=target_size,
            max_workers=max_workers
        )
    except Exception as e:
        print(f"分析过程出错: {str(e)}")
