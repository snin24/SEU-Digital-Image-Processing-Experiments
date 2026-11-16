import numpy as np
import tifffile
if __package__:
    from .conv import conv
else:
    from conv import conv


def gaussian_kernel(kernelsize, sigma):
    if not isinstance(kernelsize, (int, np.integer)) or kernelsize <= 0 or kernelsize % 2 == 0:
        raise ValueError("kernel_size 必须是正奇数")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须是有限正数")
    # ksize 为奇数
    ax = np.arange(kernelsize) - (kernelsize - 1) / 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    
    return kernel / kernel.sum()


def gaussian_filter(in_path,out_path,kernel_size,sigma):
    img  = tifffile.imread(in_path)

    kernel = gaussian_kernel(kernel_size,sigma)

    out_img = conv(img,kernel)
    pad = kernel_size // 2
    height, width = img.shape
    out_img = out_img[pad:pad + height, pad:pad + width]

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        out_img = np.clip(np.rint(out_img), info.min, info.max).astype(img.dtype)

    tifffile.imwrite(out_path,out_img)

