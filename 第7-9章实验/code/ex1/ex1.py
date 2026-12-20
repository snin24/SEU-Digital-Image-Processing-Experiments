import os

import cv2
import pywt
import numpy as np
import matplotlib.pyplot as plt


def plot_hist(arr, bins=100):
    plt.hist(np.asarray(arr).ravel(), bins=bins)
    plt.show()


def to_uint8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def removed_info(img, rec):
    # 被去除的信息 = 原图 - 重建图, 有正有负, 线性映射到 [0,255] 显示, 中灰为 0
    d = img.astype(np.float64) - rec
    m = np.abs(d).max()
    return to_uint8(d / (2 * m) * 255 + 127.5)


os.makedirs('code/ex1/out', exist_ok=True)
img = cv2.imread("images/Fig0726(a).tif", cv2.IMREAD_UNCHANGED)
H, W = img.shape

### 小波变换降噪

wavelet = 'db4'
level = 3
threshold = 30

coeffs = pywt.wavedec2(img, wavelet, level=level)   # [cA3, (cH3,cV3,cD3), (cH2,...), (cH1,...)]
# plot_hist(coeffs[1][0])                            # 观察细节系数分布, 用来选阈值


def reconstruct(details):
    # 近似系数保持不变, 用修改后的细节系数做逆变换
    rec = pywt.waverec2([coeffs[0]] + details, wavelet)
    return rec[:H, :W]


# 1. 硬阈值: |x| < T 置 0, 其余不变
hard = [tuple(pywt.threshold(d, threshold, mode='hard') for d in detail) for detail in coeffs[1:]]
# 2. 软阈值: y = sign(x) * max(0, |x| - T)
soft = [tuple(pywt.threshold(d, threshold, mode='soft') for d in detail) for detail in coeffs[1:]]
# 3. 去掉第 1 级(最高频)细节, 其余级保留
no_level1 = [tuple(d for d in detail) for detail in coeffs[1:-1]] + \
            [tuple(np.zeros_like(d) for d in coeffs[-1])]
# 4. 去掉全部细节, 只用近似系数重建
no_detail = [tuple(np.zeros_like(d) for d in detail) for detail in coeffs[1:]]

for name, details in [(f'hard-{threshold}', hard), (f'soft-{threshold}', soft),
                      ('no-level1', no_level1), ('no-detail', no_detail)]:
    rec = reconstruct(details)
    cv2.imwrite(f'code/ex1/out/dwt-{wavelet}-{name}.png', to_uint8(rec))
    cv2.imwrite(f'code/ex1/out/dwt-{wavelet}-{name}-removed.png', removed_info(img, rec))


### 空间滤波

img_mean      = cv2.blur(img, (5, 5))
img_gaussian  = cv2.GaussianBlur(img, (5, 5), sigmaX=1.5, sigmaY=1.5)
img_median    = cv2.medianBlur(img, 5)
img_bilateral = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

cv2.imwrite('code/ex1/out/spatial-mean-5.png',        img_mean)
cv2.imwrite('code/ex1/out/spatial-gaussian-5.png',    img_gaussian)
cv2.imwrite('code/ex1/out/spatial-median-5.png',      img_median)
cv2.imwrite('code/ex1/out/spatial-bilateral-9.png',   img_bilateral)
