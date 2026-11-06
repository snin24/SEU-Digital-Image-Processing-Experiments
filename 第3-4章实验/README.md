# 第 3–4 章实验：图像增强与空间滤波

[实验说明](第3-4章实验.pdf)

## 实验内容

| 实验 | 内容 | 入口脚本 |
| --- | --- | --- |
| 直方图均衡化 | 根据累计灰度概率构建映射，增强花粉图像对比度 | `ex1/ex1.py` |
| 空间滤波 | 对高斯噪声、椒盐噪声图像进行高斯滤波与中值滤波 | `ex2/main.py` |
| 图像锐化 | 拉普拉斯二阶导数锐化、高提升滤波 | `ex3/2nd_derivative_sharpen.py`、`ex3/high_boost_filter.py` |

## 目录结构

```text
第3-4章实验/
├── README.md
├── 第3-4章实验.pdf
├── 实验图片2/              # 花粉、噪声、电路板、月球和文字图像
├── ex1/
│   ├── ex1.py
│   └── out/
├── ex2/
│   ├── conv.py
│   ├── gauss_filter.py
│   ├── median_filter.py
│   ├── main.py
│   ├── plot_comparison.py
│   ├── check_filters.py
│   ├── tune_parameters.py
│   └── out/
└── ex3/
    ├── 2nd_derivative_sharpen.py
    ├── high_boost_filter.py
    └── out/
```

## 运行方法

以下命令以 Windows PowerShell 为例，从仓库根目录进入本章节目录。运行前请按照[总 README](../README.md) 安装依赖。

```powershell
Set-Location "第3-4章实验"
New-Item -ItemType Directory -Force -Path "ex1/out", "ex2/out", "ex3/out" | Out-Null

# 对 pollen1、pollen2、pollen3 做直方图均衡化
python ex1/ex1.py

# 对四幅噪声图像分别进行高斯滤波与中值滤波
python ex2/main.py

# 使用上述滤波结果生成对比图
python ex2/plot_comparison.py

# 月球图像的拉普拉斯锐化
python ex3/2nd_derivative_sharpen.py

# 文字图像的高提升滤波
python ex3/high_boost_filter.py
```

主要输出：

| 实验 | 输出位置及命名 |
| --- | --- |
| 直方图均衡化 | `ex1/out/pollen<编号>_equalization.tif` |
| 高斯滤波 | `ex2/out/<输入名>_gaussian_filter.tif` |
| 中值滤波 | `ex2/out/<输入名>_median_filter.tif` |
| 滤波对比图 | `ex2/out/filter_comparison.png` |
| 拉普拉斯锐化 | `ex3/out/blurry_moon_shapened.tif` 及 `_laplacian.tif` 中间结果显示图 |
| 高提升滤波 | `ex3/out/dipxe_text_filtered_<k>.tif` 及对应的 `_mask.tif` 掩模显示图 |

滤波默认参数：`gaussian-noise` 使用 7×7 高斯核、σ=1.1 和 7×7 中值窗口，其余三幅图像使用 5×5 高斯核、σ=1.5 和 5×5 中值窗口。高提升滤波使用 5×5 高斯核、σ=3，分别输出 k=0.5、0.7、1、2、3 的结果。

## 滤波校验与参数分析（可选）

在 `第3-4章实验` 目录下运行：

```powershell
# 对照 SciPy 校验卷积和中值滤波，并生成统计数据与图表
python ex2/check_filters.py

# 利用无噪参考图，对 gaussian-noise 搜索滤波参数
python ex2/tune_parameters.py
```

`check_filters.py` 将诊断 JSON、图表及 LaTeX 表格片段写入本章节的 `实验报告/`。`tune_parameters.py` 将选定参数写入 `ex2/tuned_parameters.json`，搜索记录和对比图写入 `ex2/out/`，并覆盖 `gaussian-noise` 的两幅滤波结果。

参数搜索使用参考图辅助评价，并考虑噪声图与参考图的灰度基底差异；指标应结合图像细节与视觉效果解读。重新运行 `main.py` 会恢复源码中的默认滤波参数。`plot_comparison.py` 的标题也使用默认参数，搜索后如需用它绘图，应同步修改标题参数。

## 结果预览

以下为仓库中已有的滤波对比图，运行 `ex2/plot_comparison.py` 可重新生成：

![高斯滤波与中值滤波效果对比](ex2/out/filter_comparison.png)

## 使用提示

- 请在 `第3-4章实验` 目录下运行命令，并确保 `实验图片2/` 中的输入图像齐全。
- 均衡化和锐化脚本需要预先创建输出目录；上面的准备命令会创建它们。
- 实验参数主要写在源码中，重复运行会覆盖同名输出文件，比较不同参数前可先另存结果。
- TIFF 结果可用支持该格式的软件查看；绘图脚本生成的 PNG 便于直接比较。锐化中间结果的显示图经过灰度映射，不代表原始有符号数值。
- 中文显示为方框时，可安装微软雅黑、黑体等字体，或修改绘图脚本的 `font.sans-serif` 设置。
- 生成的 `实验报告/` 已被 `.gitignore` 忽略。
