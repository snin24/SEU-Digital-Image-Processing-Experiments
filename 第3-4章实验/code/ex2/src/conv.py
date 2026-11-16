import numpy as  np


def conv(img, kernel):
    # 用滑动窗口批量计算完整卷积，保留原来的零填充和核翻转。
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    padded = np.pad(img, ((kh - 1, kh - 1), (kw - 1, kw - 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum('ijmn,mn->ij', windows, kernel[::-1, ::-1])
