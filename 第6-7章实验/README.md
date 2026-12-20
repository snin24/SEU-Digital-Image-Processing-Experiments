# 第 6–7 章实验：彩色分割、图像金字塔与小波边缘检测

[实验说明](第6-7章实验.pdf) · [环境准备](../README.md#环境准备)

## 实验内容

| 实验 | 内容 | 入口脚本 |
| --- | --- | --- |
| 彩色图像分割 | 在 HSV 空间用阈值分割草莓的红色果肉和黄绿色萼片 | `code/ex1/ex1.py` |
| 图像金字塔 | 构建近似金字塔与预测残差金字塔 | `code/ex2/ex2.py` |
| 小波边缘检测 | 用 `sym4` 小波进行一级、二级分解，置零部分子带后重构，得到水平/垂直边缘 | `code/ex3/ex3.py` |

## 目录结构

```text
第6-7章实验/
├── README.md
├── 第6-7章实验.pdf
├── images/
│   ├── strawberries_fullcolor.tif     # 草莓彩色图像
│   ├── car.jpg                        # 金字塔输入
│   └── Fig0723(a).tif                 # 小波边缘检测输入
└── code/
    ├── make_report_figures.py         # 合成报告配图
    ├── ex1/ex1.py                     # 输出到 ex1/out/
    ├── ex2/ex2.py                     # 输出到 ex2/out/
    └── ex3/ex3.py                     # 输出到 ex3/out/
```

## 运行方法

以下命令在**章节目录** `第6-7章实验/` 下执行，代码中的相对路径以该目录为基准。

```powershell
cd 第6-7章实验
New-Item -ItemType Directory -Force -Path "code/ex1/out", "code/ex2/out", "code/ex3/out" | Out-Null

python code/ex1/ex1.py
python code/ex2/ex2.py      # 运行时需输入金字塔起始级数 j
python code/ex3/ex3.py

# 可选：合成报告配图（需先运行上述三个脚本，并存在 实验报告/figures/ 目录）
python code/make_report_figures.py
```

## 实验说明

### 彩色图像分割

将图像转换到 HSV 空间后，仅用 `cv2.inRange` 阈值筛选，不做形态学后处理：

- 红色果肉：H 0–14（亮橙红，S≥185、V≥170）与 H 160–180（深红，S≥175；另有 S≥120、V≥150 的高亮补充区间）。
- 黄绿色萼片：H 23–38、S≥80、V≥60。

阈值依据写在源码注释中，主要用于排除杯沿、碗沿和餐巾等干扰区域。输出 `mask_red.png`、`mask_green.png`、`mask.png` 及对应的提取结果 `result_*.png`。

### 图像金字塔

图像先缩放到不超过原尺寸的 2 的幂次大小，然后逐级执行：σ=1 的高斯近似滤波 → 隔行隔列下采样得到下一级近似；再补零上采样并用高斯插值滤波（乘 4 补偿能量）得到预测图，与当前级相减得到残差。脚本生成 3 级结果，文件名按输入的 `j` 编号，如 `approx_{j}.png`、`residual_{j}.png`。残差保存时直接裁剪到 0–255，负值会丢失。

### 小波边缘检测

- 一级：`pywt.dwt2` 分解后，将近似系数和另一方向的细节系数置零再 `idwt2` 重构，得到 `horizonal_1.png`、`vertical_1.png`。
- 二级：对一级近似系数再分解并做同样处理，与一级细节一起重构，得到 `horizonal_2.png`、`vertical_2.png`。

结果经 `cv2.normalize` 线性拉伸到 0–255 后保存。文件名中的 `horizonal` 沿用源码拼写。
