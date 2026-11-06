
import os
import numpy as np
from PIL import Image


def load_img(path):
    return Image.open(path).convert("L")


def affine_transform(gray_img, A):
    old_f = np.array(gray_img, dtype=np.float64)
    height, width = old_f.shape

    Ai = np.linalg.inv(A)

    new_f = np.zeros((height, width), dtype=np.float64)

    for y in range(height):
        for x in range(width):
            q = Ai @ np.array([x, y, 1.0])

            u0 = int(np.floor(q[0]))
            v0 = int(np.floor(q[1]))

            if not (0 <= u0 < width and 0 <= v0 < height):
                continue

            du = q[0] - u0
            dv = q[1] - v0
            u1 = min(u0 + 1, width - 1)
            v1 = min(v0 + 1, height - 1)

            new_f[y, x] = (
                (1 - du) * (1 - dv) * old_f[v0, u0]
                + du * (1 - dv) * old_f[v0, u1]
                + (1 - du) * dv * old_f[v1, u0]
                + du * dv * old_f[v1, u1]
            )

    # 限制灰度范围，再转换为 uint8
    new_f = np.clip(new_f, 0, 255).astype(np.uint8)

    return Image.fromarray(new_f, mode="L")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))

    # 读取灰度图像
    gray_img = load_img(
        os.path.join(here, os.pardir, "SEU_gray.png")
    )

    w, h = gray_img.size

    outdir = os.path.join(here, "out")
    os.makedirs(outdir, exist_ok=True)

    # 旋转角度
    theta = np.radians(30)

    # 四种仿射变换矩阵
    matrices = [
        # 1. 平移
        np.array([
            [1, 0, 50],
            [0, 1, 30],
            [0, 0, 1]
        ], dtype=float),

        # 2. 旋转
        np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta),  np.cos(theta), 0],
            [0, 0, 1]
        ], dtype=float),

        # 3. 放大两倍
        np.array([
            [2, 0, 0],
            [0, 2, 0],
            [0, 0, 1]
        ], dtype=float),

        # 4. 水平剪切
        np.array([
            [1, 0.5, 0],
            [0, 1,   0],
            [0, 0,   1]
        ], dtype=float)
    ]

    # 以原图画布中心作为旋转、放缩和剪切的参考中心
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    T = np.array([
        [1, 0, cx],
        [0, 1, cy],
        [0, 0, 1]
    ], dtype=float)

    Ti = np.array([
        [1, 0, -cx],
        [0, 1, -cy],
        [0, 0, 1]
    ], dtype=float)

    # 执行变换并保存结果
    for i, A in enumerate(matrices):
        # 平移保留原有定义；其他变换以画布中心为中心
        if i == 0:
            M = A
        else:
            M = T @ A @ Ti

        new_img = affine_transform(gray_img, M)

        save_path = os.path.join(
            outdir, f"affine_{i}.png"
        )
        new_img.save(save_path)

        print(f"已保存：{save_path}")
