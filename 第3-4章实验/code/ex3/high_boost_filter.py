import os

import numpy as np
import tifffile

def conv(img, kernel):
    # 用滑动窗口批量计算完整卷积，保留原来的零填充和核翻转。
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    padded = np.pad(img, ((kh - 1, kh - 1), (kw - 1, kw - 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum('ijmn,mn->ij', windows, kernel[::-1, ::-1])


def gaussian_kernel(kernel_size, sigma):
    if not isinstance(kernel_size, (int, np.integer)) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size 必须是正奇数")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须是有限正数")
    # ksize 为奇数
    ax = np.arange(kernel_size) - (kernel_size - 1) / 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    
    return kernel / kernel.sum()

def _save_mask_view(mask, path):
    # 掩模正负值大致对称，以 0 为中心线性映射到 0~255，0 落在中灰，避免负值被截断成纯黑。
    mask = np.asarray(mask, dtype=np.float64)
    amp = float(np.abs(mask).max())
    if amp < 1e-12:
        view = np.full(mask.shape, 128, dtype=np.uint8)
    else:
        view = np.clip(np.rint(128.0 + mask * (127.0 / amp)), 0, 255).astype(np.uint8)
    tifffile.imwrite(path, view)


def high_boost_filter(in_path,out_path,k,kernel_size,sigma):
    img = tifffile.imread(in_path)

    img_bar = conv(img,gaussian_kernel(kernel_size, sigma))

    pad = kernel_size // 2
    height, width = img.shape
    img_bar = img_bar[pad:pad + height, pad:pad + width]

    g_mask = img.astype(np.float64) - img_bar
    mask_path = str(out_path).rsplit(".", 1)[0] + "_mask.tif"
    _save_mask_view(g_mask, mask_path)

    out_img = img + k * g_mask

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        out_img = np.clip(np.rint(out_img), info.min, info.max).astype(img.dtype)

    tifffile.imwrite(out_path,out_img)


if __name__ =="__main__":
    os.makedirs("第3-4章实验/code/ex3/out", exist_ok=True)
    in_path = "第3-4章实验/实验图片2/dipxe_text.tif"

    k = [0.5, 0.7, 1, 2, 3]

    for i in k:
        out_path = f"第3-4章实验/code/ex3/out/dipxe_text_filtered_{i}.tif"

        high_boost_filter(in_path, out_path, i, 5, 3)
