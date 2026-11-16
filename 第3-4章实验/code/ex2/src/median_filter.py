import os

import numpy as np
import tifffile

def median_conv(img, kernel_size):
    if not isinstance(kernel_size, (int, np.integer)) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size 必须是正奇数")
    pad = kernel_size // 2
    padded = np.pad(np.asarray(img, dtype=np.float64), pad)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_size, kernel_size)
    )
    return np.median(windows, axis=(-2, -1))


def median_filter(in_path,out_path,kernel_size):
    img  = tifffile.imread(in_path)

    out_img = median_conv(img,kernel_size)

    if np.issubdtype(img.dtype, np.integer):
            info = np.iinfo(img.dtype)
            out_img = np.clip(np.rint(out_img), info.min, info.max).astype(img.dtype)
            
    tifffile.imwrite(out_path,out_img)


if __name__ == "__main__":
    os.makedirs("第3-4章实验/code/ex2/out", exist_ok=True)
    median_filter("第3-4章实验/实验图片2/gaussian-noise.tif",
                  "第3-4章实验/code/ex2/out/gaussian-noise_median_filter.tif", 3)
