import numpy as  np
from scipy import ndimage
import cv2


def approximate_filter(img):
    return ndimage.gaussian_filter(img.astype(float), sigma=1.0, mode='mirror')

def interpolation_filter(img):
    return ndimage.gaussian_filter(img.astype(float), sigma=1.0, mode='mirror') * 4


def downscale(img):
    return img[::2, ::2]


def upscale(img):
    out = np.zeros((img.shape[0] * 2, img.shape[1] * 2), dtype=float)
    out[::2, ::2] = img
    return out


def calculate(img_j):

    img_app_filter = approximate_filter(img_j)
    img_app_filter = downscale(img_app_filter)

    img_app_next = img_app_filter

    img_pred = upscale(img_app_filter)
    img_inter = interpolation_filter(img_pred)

    img_res_next = img_j - img_inter

    return img_app_next, img_res_next


def gen_pyramid(img, level=2):
    h, w = img.shape
    H = 2 ** np.floor(np.log2(h))   
    W = 2 ** np.floor(np.log2(w))

    H = H.astype(int)
    W = W.astype(int)
    
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA) 
    
    approx_pyramid = [img.astype(float)]
    residual_pyramid = []

    img_j = img.astype(float)
    for _ in range(level):
        img_app_next, img_res_next = calculate(img_j)
        approx_pyramid.append(img_app_next)
        residual_pyramid.append(img_res_next)
        img_j = img_app_next

    return approx_pyramid, residual_pyramid


img = cv2.imread("images/car.jpg",cv2.IMREAD_GRAYSCALE)


j = int(input("请输入金字塔起始级数 j："))
level = 3

approx_pyramid, residual_pyramid = gen_pyramid(img, level + 1)

for i in range(1, level + 1):
    temp = np.clip(approx_pyramid[i], 0, 255).astype(np.uint8)
    cv2.imwrite(f"code/ex2/out/approx_{j - i + 1}.png", temp)

for i in range(1, level + 1):
    temp = np.clip(residual_pyramid[i], 0, 255).astype(np.uint8)
    cv2.imwrite(f"code/ex2/out/residual_{j - i + 1}.png", temp)