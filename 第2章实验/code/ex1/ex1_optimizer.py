import os

from PIL import Image
import numpy as np


def load_img(path):  # return gray img
    img = Image.open(path)
    gray_img = img.convert("L")
    return gray_img


def resize_nearest_neighbor(gray_img, ratio):
    if ratio <= 0:
        raise ValueError("ratio 必须大于 0")

    old_f = np.array(gray_img, dtype=np.float64)
    old_height, old_width = old_f.shape

    new_height = round(ratio * old_height)
    new_width = round(ratio * old_width)

    new_f = np.zeros((new_height, new_width), dtype=np.float64)

    for y in range(new_height):
        for x in range(new_width):
            old_y = (y + 0.5) / ratio - 0.5
            old_x = (x + 0.5) / ratio - 0.5

            # 四舍五入：floor(t + 0.5) 恒向上，避免 round() 在 t.5 时取偶
            old_y = int(np.floor(old_y + 0.5))
            old_x = int(np.floor(old_x + 0.5))

            old_y = max(0, min(old_y, old_height - 1))
            old_x = max(0, min(old_x, old_width - 1))

            new_f[y, x] = old_f[old_y, old_x]

    new_f = np.clip(new_f, 0, 255).astype(np.uint8)
    new_img = Image.fromarray(new_f, mode="L")
    new_img.save(f"第2章实验/code/ex1/out/nn/{ratio}.png")


def resize_bilinear(gray_img, ratio):
    if ratio <= 0:
        raise ValueError("ratio 必须大于 0")

    old_f = np.array(gray_img, dtype=np.float64)
    old_height, old_width = old_f.shape

    new_height = round(ratio * old_height)
    new_width = round(ratio * old_width)

    # 生成目标图像每一行、每一列对应的原图坐标
    old_y = (np.arange(new_height) + 0.5) / ratio - 0.5
    old_x = (np.arange(new_width) + 0.5) / ratio - 0.5

    i = np.floor(old_y).astype(int)
    j = np.floor(old_x).astype(int)

    a = old_y - i
    b = old_x - j

    i0 = np.clip(i, 0, old_height - 1)
    i1 = np.clip(i + 1, 0, old_height - 1)
    j0 = np.clip(j, 0, old_width - 1)
    j1 = np.clip(j + 1, 0, old_width - 1)

    # 利用广播计算整幅图像
    A = a[:, None]
    B = b[None, :]

    f00 = old_f[i0[:, None], j0[None, :]]
    f01 = old_f[i0[:, None], j1[None, :]]
    f10 = old_f[i1[:, None], j0[None, :]]
    f11 = old_f[i1[:, None], j1[None, :]]

    new_f = (
        (1 - A) * (1 - B) * f00
        + (1 - A) * B * f01
        + A * (1 - B) * f10
        + A * B * f11
    )

    new_f = np.clip(new_f, 0, 255).astype(np.uint8)
    new_img = Image.fromarray(new_f, mode="L")
    new_img.save(f"第2章实验/code/ex1/out/bl/{ratio}.png")


def bicubic_conv(t):
    abs_t = abs(t)
    a = -0.5

    if abs_t <= 1:
        return 1 - (a + 3) * abs_t**2 + (a + 2) * abs_t**3
    elif abs_t <= 2:
        return a * (abs_t**3 - 5 * abs_t**2 + 8 * abs_t - 4)
    else:
        return 0


def resize_bicubic(gray_img, ratio):
    if ratio <= 0:
        raise ValueError("ratio 必须大于 0")

    old_f = np.array(gray_img, dtype=np.float64)
    old_height, old_width = old_f.shape

    new_height = round(ratio * old_height)
    new_width = round(ratio * old_width)

    # 生成原图坐标：old_x 对应宽度，old_y 对应高度
    old_y = (np.arange(new_height) + 0.5) / ratio - 0.5
    old_x = (np.arange(new_width) + 0.5) / ratio - 0.5

    i = np.floor(old_y).astype(int)
    j = np.floor(old_x).astype(int)

    # 计算小数偏移
    dy = old_y - i
    dx = old_x - j

    new_f = np.zeros((new_height, new_width), dtype=np.float64)

    # 遍历 4×4 邻域，每次处理整幅目标图像
    for m in range(-1, 3):
        src_y = np.clip(i + m, 0, old_height - 1)
        wy = np.array([bicubic_conv(t - m) for t in dy])

        for n in range(-1, 3):
            src_x = np.clip(j + n, 0, old_width - 1)
            wx = np.array([bicubic_conv(t - n) for t in dx])

            pixels = old_f[src_y[:, None], src_x[None, :]]

            new_f += (
                pixels
                * wy[:, None]
                * wx[None, :]
            )

    # 转换为灰度图并保存
    new_f = np.clip(new_f, 0, 255).astype(np.uint8)
    new_img = Image.fromarray(new_f, mode="L")
    new_img.save(f"第2章实验/code/ex1/out/bc/{ratio}.png")


if __name__ == "__main__":
    for method in ("nn", "bl", "bc"):
        os.makedirs(f"第2章实验/code/ex1/out/{method}", exist_ok=True)
    img = load_img("第2章实验/实验图片1/SEU_gray.png")

    ratios = [0.5, 1.5, 2, 3]

    for ratio in ratios:
        resize_nearest_neighbor(img, ratio)
        resize_bilinear(img, ratio)
        resize_bicubic(img, ratio)
