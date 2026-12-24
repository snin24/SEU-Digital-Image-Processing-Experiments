import os

import cv2
import numpy as np

os.makedirs('code/ex2/out', exist_ok=True)

# 胸片三个通道完全相同, 直接按灰度读入
img = cv2.imread('images/patient_xray.png', cv2.IMREAD_GRAYSCALE)
logo = cv2.imread('images/patient_no.png', cv2.IMREAD_GRAYSCALE)

h, w = img.shape
lh, lw = logo.shape

# 水印放到与胸片同尺寸的画布上: 水平居中, 垂直居中后下移 400 像素(腹部区域)
logo_full = np.zeros_like(img)
y0, x0 = (h - lh) // 2, (w - lw) // 2
logo_full[y0 + 400:y0 + lh + 400, x0:x0 + lw] = logo


### (1) 可见水印: f_w = (1 - alpha) f + alpha w

for alpha in [0.05, 0.1]:
    logoed_img = (1 - alpha) * img + alpha * logo_full
    logoed_img = np.clip(logoed_img, 0, 255).astype(np.uint8)
    cv2.imwrite(f'code/ex2/out/logoed-img-{alpha}.png', logoed_img)


### (2) 不可见水印 (LSB): f_w = 4 (f // 4) + w // 64

lsb_img = 4 * (img // 4) + logo_full // 64       # f 的两个最低位置 0, w 的两个最高位移到最低位
cv2.imwrite('code/ex2/out/lsb-img.png', lsb_img)  # 无损格式(png)


def extract_lsb(f_w):
    # 最高 6 比特置 0, 只剩 0~3, 再放大到 [0, 255]
    return (f_w % 4) * 85


cv2.imwrite('code/ex2/out/lsb-extracted.png', extract_lsb(lsb_img))

# 压缩后的含水印图像
jpeg_quality = 90
cv2.imwrite(f'code/ex2/out/lsb-img-q{jpeg_quality}.jpg', lsb_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
lsb_jpg = cv2.imread(f'code/ex2/out/lsb-img-q{jpeg_quality}.jpg', cv2.IMREAD_GRAYSCALE)
cv2.imwrite(f'code/ex2/out/lsb-extracted-q{jpeg_quality}.png', extract_lsb(lsb_jpg))


### (2) 频域嵌入 (DCT): c_i' = c_i (1 + alpha w_i)

K = 1000          # 嵌入水印的系数个数
alpha_dct = 0.1   # 嵌入强度
T = 0.5           # 检测阈值

rng = np.random.default_rng(56789)
wm = rng.standard_normal(K)                    # K 个标准高斯伪随机数, 即水印

C = cv2.dct(img.astype(np.float32))            # 整幅图像的二维 DCT
mag = np.abs(C).ravel()
mag[0] = 0                                     # 不修改直流分量
idx = np.argsort(mag)[::-1][:K]                # K 个幅值最大的系数位置
c = C.ravel()[idx].copy()

C_w = C.copy().ravel()
C_w[idx] = c * (1 + alpha_dct * wm)
dct_img = cv2.idct(C_w.reshape(C.shape))
dct_img = np.clip(np.round(dct_img), 0, 255).astype(np.uint8)
cv2.imwrite('code/ex2/out/dct-img.png', dct_img)
for q in [jpeg_quality, 50]:
    cv2.imwrite(f'code/ex2/out/dct-img-q{q}.jpg', dct_img, [cv2.IMWRITE_JPEG_QUALITY, q])


def detect_nonblind(test_img, wm):
    # 非盲检测: 需要原图的系数 c, 估计 w_hat = (c_hat - c) / (alpha c), 与 w 求相关系数
    c_hat = cv2.dct(test_img.astype(np.float32)).ravel()[idx]
    w_hat = (c_hat - c) / (alpha_dct * c)
    if np.std(w_hat) == 0:                     # 未加水印的原图: w_hat 全为 0, 相关系数记为 0
        return 0.0
    return np.corrcoef(w_hat, wm)[0, 1]


def detect_blind(test_img, wm):
    # 盲检测: 只用待测图像的系数 c_hat 与水印 w 计算相似度
    c_hat = cv2.dct(test_img.astype(np.float32)).ravel()[idx]
    return np.sum(c_hat * wm) / (np.sqrt(np.sum(c_hat ** 2)) * np.sqrt(np.sum(wm ** 2)))


wm_fake = np.random.default_rng(1).standard_normal(K)   # 一个错误的水印, 用于对照
tests = [('original', img), ('watermarked', dct_img)] + \
        [(f'jpeg q{q}', cv2.imread(f'code/ex2/out/dct-img-q{q}.jpg', cv2.IMREAD_GRAYSCALE)) for q in [jpeg_quality, 50]]
for name, test in tests:
    g = detect_nonblind(test, wm)
    print(f'{name:12s} non-blind gamma={g:.4f} D={int(g >= T)}  '
          f'fake gamma={detect_nonblind(test, wm_fake):.4f}  '
          f'blind gamma={detect_blind(test, wm):.4f}')
