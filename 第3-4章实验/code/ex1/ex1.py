import numpy as np
import tifffile
import os

def equalization(in_path, out_path):
    img = tifffile.imread(in_path)
    levels = np.iinfo(img.dtype).max + 1

    # 批量统计灰度频数、计算累计概率，再通过查找表映射整幅图像。
    counts = np.bincount(img.ravel(), minlength=levels)
    probabilities = counts / img.shape[0] / img.shape[1]
    mapping = np.rint((levels - 1) * np.cumsum(probabilities)).astype(img.dtype)
    tifffile.imwrite(out_path, mapping[img])

if __name__ =="__main__":
    os.makedirs("第3-4章实验/code/ex1/out", exist_ok=True)
    for i in range(1,4):
        in_path = f"第3-4章实验/实验图片2/pollen{i}.tif"
        out_path = f"第3-4章实验/code/ex1/out/pollen{i}_equalization.tif"
        equalization(in_path,out_path)
