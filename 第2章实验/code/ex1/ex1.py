import os

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt


def load_img(path):  # return gray img
    img = Image.open(path)
    gray_img = img.convert("L")
    return gray_img


def resize_nearest_neighbor(gray_img, ratio):
    if ratio <= 0:
        raise ValueError("ratio 必须大于 0")

    old_f = np.array(gray_img, dtype=np.uint8)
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

    old_f = np.array(gray_img, dtype=np.uint8)
    old_height, old_width = old_f.shape

    new_height = round(ratio * old_height)
    new_width = round(ratio * old_width)

    new_f = np.zeros((new_height, new_width), dtype=np.float64)

    for y in range(new_height):
        for x in range(new_width):
            old_y = (y + 0.5) / ratio - 0.5
            old_x = (x + 0.5) / ratio - 0.5

            i = int(np.floor(old_y))
            j = int(np.floor(old_x))

            a = old_y - i
            b = old_x - j

            y0 = max(0, min(i, old_height - 1))
            y1 = max(0, min(i + 1, old_height - 1))
            x0 = max(0, min(j, old_width - 1))
            x1 = max(0, min(j + 1, old_width - 1))

            new_f[y, x] = (
                (1 - a) * (1 - b) * old_f[y0, x0]
                + (1 - a) * b * old_f[y0, x1]
                + a * (1 - b) * old_f[y1, x0]
                + a * b * old_f[y1, x1]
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

    old_f = np.array(gray_img, dtype=np.uint8)
    old_height, old_width = old_f.shape

    new_height = round(ratio * old_height)
    new_width = round(ratio * old_width)

    new_f = np.zeros((new_height, new_width), dtype=np.float64)

    for y in range(new_height):
        for x in range(new_width):
            old_y = (y + 0.5) / ratio - 0.5
            old_x = (x + 0.5) / ratio - 0.5

            # 找到邻域基准位置
            i = int(np.floor(old_y))
            j = int(np.floor(old_x))

            value = 0.0

            for m in range(-1, 3):
                for n in range(-1, 3):
                    src_y = max(0, min(i + m, old_height - 1))
                    src_x = max(0, min(j + n, old_width - 1))

                    wy = bicubic_conv(old_y - (i + m))
                    wx = bicubic_conv(old_x - (j + n))

                    value += old_f[src_y, src_x] * wy * wx

            new_f[y, x] = value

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
