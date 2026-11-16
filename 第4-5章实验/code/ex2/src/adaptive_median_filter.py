import numpy as np
import tifffile

def adaptive_median_conv(img, max_size=7):
    """从 3×3 开始扩大窗口，进行二维灰度图的自适应中值滤波。"""
    if (isinstance(max_size, (bool, np.bool_))
            or not isinstance(max_size, (int, np.integer))
            or max_size < 3 or max_size % 2 == 0):
        raise ValueError("max_size 必须是大于等于 3 的奇数")
    img = np.asarray(img)
    if img.ndim != 2 or img.size == 0:
        raise ValueError("输入必须是非空的二维灰度图")
    if img.dtype.kind not in "uif" or not np.isfinite(img).all():
        raise ValueError("图像必须包含有限的实数像素值")

    result = img.copy()
    pending = np.ones(img.shape, dtype=bool)
    for size in range(3, max_size + 1, 2):
        # 复制边界，避免补零引入额外的椒噪声。
        padded = np.pad(img, size // 2, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(
            padded, (size, size)
        )
        
        active_windows = windows[pending]

        z_min = active_windows.min(axis=(-2, -1))
        z_max = active_windows.max(axis=(-2, -1))
        z_xy = img[pending]

        z_med = np.median(active_windows, axis=(-2, -1))

        valid_median = (z_min < z_med) & (z_med < z_max)

        valid_pixel = (z_min < z_xy) & (z_xy < z_max)
        
        values = np.where(valid_pixel, z_xy, z_med)
        
        if size == max_size:
            result[pending] = np.where(valid_median, values, z_med)
            break
        
        current = result[pending]
        current[valid_median] = values[valid_median]
        result[pending] = current
        pending[pending] = ~valid_median
        if not pending.any():
            break
    return result


def adaptive_median_filter(in_path, out_path, max_size=7):
    img  = tifffile.imread(in_path)

    out_img = adaptive_median_conv(img, max_size)

    if np.issubdtype(img.dtype, np.integer):
            info = np.iinfo(img.dtype)
            out_img = np.clip(np.rint(out_img), info.min, info.max).astype(img.dtype)
            
    tifffile.imwrite(out_path, out_img, photometric="minisblack")
    return out_img
