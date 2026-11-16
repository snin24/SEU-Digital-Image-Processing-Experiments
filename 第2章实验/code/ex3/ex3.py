import cv2
import numpy as np
import os

# =========================
# 1. 路径配置
# =========================
REFERENCE_PATH = "第2章实验/实验图片1/SEU_gray.png"
OUTPUT_DIR = "第2章实验/code/ex3/out"

i = input("请输入仿射变换图像编号 i：").strip()
MOVING_PATH = f"第2章实验/code/ex2/out/affine_{i}.png"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, f"registered_{i}.png")
MATCH_PATH = os.path.join(OUTPUT_DIR, f"matches_{i}.png")


# =========================
# 2. 手动选择 4 对控制点
# =========================
def select_control_points(reference, moving):
    """
    左图点选参考点，再点右图对应点。
    固定选择 4 对控制点。
    Enter 确认，u 撤销，Esc 取消。
    """

    h_ref, w_ref = reference.shape
    h_mov, w_mov = moving.shape

    # 将两张图放在同一画布上
    # 注意：允许两张图的高度不同
    canvas_height = max(h_ref, h_mov)
    canvas_gray = np.zeros(
        (canvas_height, w_ref + w_mov), dtype=np.uint8
    )
    canvas_gray[:h_ref, :w_ref] = reference
    canvas_gray[:h_mov, w_ref:w_ref + w_mov] = moving

    canvas = cv2.cvtColor(canvas_gray, cv2.COLOR_GRAY2BGR)

    ref_pts, mov_pts = [], []
    pending = None

    def redraw():
        img = canvas.copy()

        # 绘制已经确认的 4 对控制点
        for idx, (rp, mp) in enumerate(zip(ref_pts, mov_pts)):
            rp_int = tuple(map(int, rp))
            mp_int = (int(mp[0]) + w_ref, int(mp[1]))

            cv2.circle(img, rp_int, 5, (0, 255, 0), -1)
            cv2.circle(img, mp_int, 5, (0, 255, 0), -1)

            # 给对应点标注相同编号
            cv2.putText(
                img, str(idx + 1), rp_int,
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255), 2
            )
            cv2.putText(
                img, str(idx + 1), mp_int,
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255), 2
            )

        # 绘制尚未配对的参考点
        if pending is not None:
            cv2.circle(
                img, tuple(map(int, pending)),
                5, (0, 255, 255), -1
            )

        return img

    def on_mouse(event, x, y, flags, param):
        nonlocal pending

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # 已经选满 4 对，不再接受新点
        if len(ref_pts) >= 4:
            return

        # 第一次点击：选择左图中的参考点
        if pending is None:
            if x < w_ref and y < h_ref:
                pending = (float(x), float(y))

        # 第二次点击：选择右图中的对应点
        else:
            if x >= w_ref and x < w_ref + w_mov and y < h_mov:
                ref_pts.append(pending)
                mov_pts.append(
                    (float(x - w_ref), float(y))
                )
                pending = None

    window = "Select 4 Pairs of Control Points"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    print("请依次选择左图和右图中的对应点。")
    print("共选择 4 对，Enter 确认，u 撤销，Esc 取消。")

    while True:
        cv2.imshow(window, redraw())
        key = cv2.waitKey(20) & 0xFF

        # 只有选满 4 对且没有未配对点时才能确认
        if key in (10, 13) and len(ref_pts) == 4 and pending is None:
            break

        # 撤销上一步
        if key == ord("u"):
            if pending is not None:
                pending = None
            elif ref_pts:
                ref_pts.pop()
                mov_pts.pop()

        # 取消操作
        elif key == 27:
            cv2.destroyWindow(window)
            raise RuntimeError("用户取消了控制点选择。")

    match_image = redraw()
    cv2.destroyWindow(window)

    print(f"控制点选择完成：{len(ref_pts)} 对")

    return (
        np.asarray(ref_pts, dtype=np.float64),
        np.asarray(mov_pts, dtype=np.float64),
        match_image
    )


# =========================
# 3. 拟合 8 参数双线性模型
# =========================
def fit_bilinear(ref_pts, mov_pts):
    """
    参考图坐标 (x, y) -> 待配准图坐标 (u, v)

    u = a1*x + a2*y + a3*x*y + a4
    v = b1*x + b2*y + b3*x*y + b4
    """

    x = ref_pts[:, 0]
    y = ref_pts[:, 1]

    u = mov_pts[:, 0]
    v = mov_pts[:, 1]

    K = np.column_stack([
        x,
        y,
        x * y,
        np.ones_like(x)
    ])

    if np.linalg.matrix_rank(K) < 4:
        raise RuntimeError(
            "控制点分布不满足模型求解条件，"
            "请重新选择分布更合理的控制点。"
        )

    # 最小二乘拟合
    a, _, _, _ = np.linalg.lstsq(K, u, rcond=None)
    b, _, _, _ = np.linalg.lstsq(K, v, rcond=None)

    print("\n拟合得到的双线性模型：")
    print(
        f"u = {a[0]:.6f}x + {a[1]:.6f}y "
        f"+ {a[2]:.8f}xy + {a[3]:.6f}"
    )
    print(
        f"v = {b[0]:.6f}x + {b[1]:.6f}y "
        f"+ {b[2]:.8f}xy + {b[3]:.6f}"
    )

    # 输出控制点拟合误差
    pred_u = K @ a
    pred_v = K @ b

    errors = np.sqrt(
        (pred_u - u) ** 2 + (pred_v - v) ** 2
    )

    print(f"控制点平均拟合误差：{np.mean(errors):.4f} 像素")
    print(f"控制点最大拟合误差：{np.max(errors):.4f} 像素")

    return a, b


# =========================
# 4. 执行双线性后向映射
# =========================
def register_image(reference, moving, a, b):
    """
    遍历参考图像的每个像素，
    计算其在待配准图中的采样坐标，
    使用 cv2.remap 完成映射。
    """

    h_ref, w_ref = reference.shape

    X, Y = np.meshgrid(
        np.arange(w_ref, dtype=np.float32),
        np.arange(h_ref, dtype=np.float32)
    )

    map_x = (
        a[0] * X
        + a[1] * Y
        + a[2] * X * Y
        + a[3]
    ).astype(np.float32)

    map_y = (
        b[0] * X
        + b[1] * Y
        + b[2] * X * Y
        + b[3]
    ).astype(np.float32)

    registered = cv2.remap(
        moving,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return registered


# =========================
# 5. 主程序
# =========================
def main():
    reference = cv2.imdecode(
        np.fromfile(REFERENCE_PATH, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
    )
    moving = cv2.imdecode(
        np.fromfile(MOVING_PATH, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
    )

    if reference is None:
        raise FileNotFoundError(
            f"无法读取参考图像：{REFERENCE_PATH}"
        )

    if moving is None:
        raise FileNotFoundError(
            f"无法读取待配准图像：{MOVING_PATH}"
        )

    print("参考图尺寸：", reference.shape)
    print("待配准图尺寸：", moving.shape)

    # 1. 手动选择 4 对控制点
    ref_pts, mov_pts, match_image = select_control_points(
        reference, moving
    )

    # 2. 拟合双线性模型
    a, b = fit_bilinear(ref_pts, mov_pts)

    # 3. 执行图像配准
    registered = register_image(
        reference, moving, a, b
    )

    # 4. 保存结果
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cv2.imencode(".png", registered)[1].tofile(OUTPUT_PATH)
    cv2.imencode(".png", match_image)[1].tofile(MATCH_PATH)

    print("\n处理完成！")
    print("配准结果：", os.path.abspath(OUTPUT_PATH))
    print("控制点匹配图：", os.path.abspath(MATCH_PATH))

    # 5. 显示结果
    cv2.imshow("Reference", reference)
    cv2.imshow("Moving", moving)
    cv2.imshow("Manual Control Point Matches", match_image)
    cv2.imshow("Registered", registered)

    print("按任意键关闭窗口。")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()