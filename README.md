# 数字图像处理实验

本仓库为东南大学计算机科学与技术专业《数字图像处理》课程实验，包含 Python 实现、输入图像及处理结果。

## 章节导航

- [第 2 章：图像几何处理](第2章实验/README.md)——图像插值缩放、仿射变换与手动配准。
- [第 3–4 章：图像增强与空间滤波](第3-4章实验/README.md)——直方图均衡化、高斯与中值滤波、图像锐化。
- [第 4–5 章：频域陷波与自适应中值滤波](第4-5章实验/README.md)——周期干扰抑制、普通中值与自适应中值滤波对比。

各章节 README 包含目录结构、运行命令、实验参数和输出说明。

## 环境准备

实际使用的 Conda 环境为 `digital-image-pro`，Python 版本为 3.12.15。依赖版本记录在 [requirements.txt](requirements.txt) 中。

```powershell
conda create -n digital-image-pro python=3.12
conda activate digital-image-pro
python -m pip install -r requirements.txt
```

已有该环境时跳过创建命令。安装完成后，按对应章节 README 进入章节目录运行实验。
