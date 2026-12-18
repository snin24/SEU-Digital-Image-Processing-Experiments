"""合成第6-7章实验报告配图（在 第6-7章实验/ 目录下运行）。"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

OUT = '实验报告/figures/'
DPI = 200


def read_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def read_color(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_row(panels, titles, name, same_height=None, cmap=None, normalize=False):
    """panels: 图像列表；same_height: 统一显示高度（最近邻缩放）；normalize: 各子图按自身最大最小线性拉伸显示。"""
    if normalize:
        panels = [cv2.normalize(p.astype(float), None, 0, 255, cv2.NORM_MINMAX) for p in panels]
    if same_height is not None:
        scaled = []
        for p in panels:
            s = same_height / p.shape[0]
            w = max(1, round(p.shape[1] * s))
            scaled.append(cv2.resize(p, (w, same_height), interpolation=cv2.INTER_NEAREST))
        panels = scaled
    n = len(panels)
    widths = [p.shape[1] for p in panels]
    fig_w = sum(widths) / 100 + 0.4 * n
    fig, axes = plt.subplots(1, n, figsize=(fig_w, panels[0].shape[0] / 100 + 0.6),
                             gridspec_kw={'width_ratios': widths})
    if n == 1:
        axes = [axes]
    for ax, p, t in zip(axes, panels, titles):
        ax.imshow(p, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(t, fontsize=13)
        ax.axis('off')
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT + name, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print('saved', OUT + name)


# ---------------- 题目1：草莓分割 ----------------
origin = read_color('images/strawberries_fullcolor.tif')
mask_red = read_gray('code/ex1/out/mask_red.png')
mask_green = read_gray('code/ex1/out/mask_green.png')
mask = read_gray('code/ex1/out/mask.png')
result_red = read_color('code/ex1/out/result_red.png')
result_green = read_color('code/ex1/out/result_green.png')
result = read_color('code/ex1/out/result.png')

save_row([origin, mask_red, mask_green, mask],
         ['(a) 原图', '(b) 红色果肉掩模', '(c) 绿色萼片掩模', '(d) 合并掩模'],
         'strawberry_mask.png', same_height=400, cmap='gray')

save_row([result_red, result_green, result],
         ['(a) 红色果肉提取', '(b) 绿色萼片提取', '(c) 草莓分割结果'],
         'strawberry_result.png', same_height=400)

# ---------------- 题目2：近似金字塔与残差金字塔 ----------------
example_j = 1
approx = [read_gray(f'code/ex2/out/approx_{example_j - i}.png') for i in range(3)]
residual = [read_gray(f'code/ex2/out/residual_{example_j - i}.png') for i in range(3)]

save_row(approx,
         ['(a) 第 $j$ 级 256×128', '(b) 第 $j-1$ 级 128×64',
          '(c) 第 $j-2$ 级 64×32'],
         'pyramid_approx.png', same_height=256, cmap='gray')

save_row(residual,
         ['(a) 第 $j$ 级残差 256×128', '(b) 第 $j-1$ 级残差 128×64', '(c) 第 $j-2$ 级残差 64×32'],
         'pyramid_residual.png', same_height=256, cmap='gray', normalize=True)

# ---------------- 题目3：小波边缘检测 ----------------
fig0723 = read_gray('images/Fig0723(a).tif')
h1 = read_gray('code/ex3/out/horizonal_1.png')
v1 = read_gray('code/ex3/out/vertical_1.png')
h2 = read_gray('code/ex3/out/horizonal_2.png')
v2 = read_gray('code/ex3/out/vertical_2.png')

save_row([fig0723, h1, v1, h2, v2],
         ['(a) 原图', '(b) 一级水平边缘', '(c) 一级垂直边缘',
          '(d) 二级水平边缘', '(e) 二级垂直边缘'],
         'wavelet_edges.png', same_height=256, cmap='gray')
