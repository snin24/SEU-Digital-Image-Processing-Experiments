import os

import numpy as  np
import tifffile

def conv(img, kernel):
    # 用滑动窗口批量计算完整卷积，保留原来的零填充和核翻转。
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    padded = np.pad(img, ((kh - 1, kh - 1), (kw - 1, kw - 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum('ijmn,mn->ij', windows, kernel[::-1, ::-1])


def _save_display_copy(mask, path):
    # 中间结果带负号，按最小-最大值线性拉伸到 0~255 后才便于查看或放进报告。
    mask = np.asarray(mask, dtype=np.float64)
    lo, hi = float(mask.min()), float(mask.max())
    if hi - lo < 1e-12:
        view = np.zeros(mask.shape, dtype=np.uint8)
    else:
        view = np.clip(np.rint((mask - lo) * (255.0 / (hi - lo))), 0, 255).astype(np.uint8)
    tifffile.imwrite(path, view)


def second_sharpen(in_path, out_path):
    img = tifffile.imread(in_path)

    kernel = np.array([[1,1,1],
                      [1,-8,1],
                      [1,1,1]])
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("锐化核的尺寸必须是奇数")

    laplacian = conv(img, kernel)

    pad_h, pad_w = kh // 2, kw // 2
    height, width = img.shape
    laplacian = laplacian[pad_h:pad_h + height, pad_w:pad_w + width]

    # 二阶导数带负值，存成 8 位拉伸图才便于查看。
    laplacian_path = str(out_path).rsplit(".", 1)[0] + "_laplacian.tif"
    _save_display_copy(laplacian, laplacian_path)

    out_img = img.astype(np.float64) - laplacian

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        out_img = np.clip(np.rint(out_img), info.min, info.max).astype(img.dtype)

    tifffile.imwrite(out_path, out_img)


if __name__ == "__main__":
    os.makedirs("第3-4章实验/code/ex3/out", exist_ok=True)
    second_sharpen("第3-4章实验/实验图片2/blurry_moon.tif",
                   "第3-4章实验/code/ex3/out/blurry_moon_shapened.tif")
