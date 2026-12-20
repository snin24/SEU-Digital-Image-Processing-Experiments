# 第 7–9 章实验：小波去噪、数字水印与形态学处理

[实验说明](第7-9章实验.docx) · [环境准备](../README.md#环境准备)

## 实验内容

| 实验 | 内容 | 入口脚本 |
| --- | --- | --- |
| 图像去噪 | `db4` 小波三级分解 + 硬阈值去噪，并与均值、高斯、中值、双边滤波对比 | `code/ex1/ex1.py` |
| 数字水印 | 在 X 光图像上嵌入可见水印（线性混合）和不可见水印（LSB） | `code/ex2/ex2.py` |
| 形态学处理 | 用开运算去除字符图像噪点，用闭运算填补字符断裂/孔洞 | `code/ex3/ex3.py` |

## 目录结构

```text
第7-9章实验/
├── README.md
├── 第7-9章实验.docx
├── images/
│   ├── Fig0726(a).tif                 # 含噪图像
│   ├── patient_xray.png               # 水印宿主图像
│   ├── patient_no.png                 # 水印内容
│   ├── charactor_01.png               # 含噪点字符图像
│   └── charactor_02.png               # 含断裂字符图像
└── code/
    ├── ex1/ex1.py                     # 输出到 ex1/out/
    ├── ex2/ex2.py                     # 输出到 ex2/out/
    └── ex3/ex3.py                     # 输出到 ex3/out/
```

## 运行方法

以下命令在**章节目录** `第7-9章实验/` 下执行，代码中的相对路径以该目录为基准。

```powershell
cd 第7-9章实验
New-Item -ItemType Directory -Force -Path "code/ex1/out", "code/ex2/out", "code/ex3/out" | Out-Null

python code/ex1/ex1.py
python code/ex2/ex2.py
python code/ex3/ex3.py
```

## 实验说明

### 图像去噪

| 方法 | 默认参数 | 输出文件（位于 `code/ex1/out/`） |
| --- | --- | --- |
| 小波硬阈值 | `db4`，3 级，细节系数阈值 30 | `dwt2-proc-img-db4-30.png` |
| 均值滤波 | `5×5` | `spatial-mean-5.png` |
| 高斯滤波 | `5×5`，σ=1.5 | `spatial-gaussian-5.png` |
| 中值滤波 | `5×5` | `spatial-median-5.png` |
| 双边滤波 | `d=9`，`sigmaColor=sigmaSpace=75` | `spatial-bilateral-9.png` |

修改 `threshold` 或小波基后，输出文件名会随阈值变化；更换小波基时需同步修改文件名中的 `db4`。

### 数字水印

- **可见水印**：将 `patient_no.png` 放到图像中下部，按 `(1-α)·img + α·logo` 混合，默认 `α=0.1`，输出 `logoed-img-0.1.png`。
- **不可见水印（LSB）**：将水印二值化后写入宿主图像最低位平面，输出 `lsb-img.png`；再取最低位提取水印，输出 `lsb-extracted.png`。LSB 结果必须保存为 PNG 等无损格式，JPEG 压缩会破坏水印。

### 形态学处理

| 输入 | 操作 | 结构元素 | 输出文件（位于 `code/ex3/out/`） |
| --- | --- | --- | --- |
| `charactor_01.png` | 开运算（先腐蚀后膨胀），去除噪点 | `9×9` 椭圆 | `character_1_proc.png`、`character_1_residual.png` |
| `charactor_02.png` | 闭运算（先膨胀后腐蚀），填补断裂 | `9×9` 矩形 | `character_2_proc.png`、`character_2_residual.png` |

`*_residual.png` 为处理前后的绝对差，用于观察被去除或填补的部分。源码中保留了其他结构元素的注释，可切换比较。
