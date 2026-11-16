import numpy as np
import tifffile
import matplotlib.pyplot as plt


def show_histogram(image, title):
    plt.figure()
    plt.hist(image.ravel(), bins=256, range=(image.min(), image.max()))
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Pixel Count")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


in_path = "第4-5章实验/实验图片3/cassini.tif"
out_path = "第4-5章实验/code/ex1/out/cassini_fft.tif"

img = tifffile.imread(in_path)

F_img = np.fft.fft2(img)
F_img = np.fft.fftshift(F_img)

magnitude = np.abs(F_img)
#大多数的点的灰度都很小，所以我们取对数 ，拉高对比度
spectrum = np.log1p(magnitude)

# show_histogram(spectrum,"spectrum")

#由于spectrum是取对数的，所以其灰度大多聚集在很小的区域内，所以我们映射到 0~255的范围内。若要查看灰度直方图，使用上面定义的show_histogram函数
low = spectrum.min()
high = spectrum.max()
spectrum_u8 = (
    np.rint((spectrum - low) / (high - low) * 255).astype(np.uint8)
    if high > low else np.zeros_like(spectrum, dtype=np.uint8)
)

tifffile.imwrite(out_path,spectrum_u8)


col_mean = np.mean(spectrum_u8,axis=0)
row_mean = np.mean(spectrum_u8,axis=1)

# # 每列均值
# plt.subplot(1, 2, 1)
# plt.plot(col_mean)
# plt.title("Column Mean")
# plt.xlabel("Column Index")
# plt.ylabel("Mean Intensity")
# plt.grid()

# # 每行均值
# plt.subplot(1, 2, 2)
# plt.plot(row_mean)
# plt.title("Row Mean")
# plt.xlabel("Row Index")
# plt.ylabel("Mean Intensity")
# plt.grid()

# plt.tight_layout()
# plt.show()

threhold = 115
mask = (col_mean[np.newaxis, :] > threhold) & (row_mean[:, np.newaxis] < 127)


H = np.ones(img.shape, dtype=np.float64)

H[mask] = 0.0


F_filtered = F_img * H
F_noise = F_img * (1.0 - H)

spectrum_filtered = spectrum_u8 * H
spectrum_filtered = spectrum_filtered.astype(np.uint8)

H = H*255
H = H.astype(np.uint8)


tifffile.imwrite("第4-5章实验/code/ex1/out/flitered_spectrum_freq.tif",spectrum_filtered)
tifffile.imwrite("第4-5章实验/code/ex1/out/notch_fliter_freq.tif",H)

noise_img = np.fft.ifftshift(F_noise)
noise_img = np.fft.ifft2(noise_img)

#我们不能取绝对值，因为这里的noise_img的实部有正有负
noise_img = noise_img.real

# show_histogram(noise_img,"noise_img")
#处理原因同spectrum
low = noise_img.min()
high = noise_img.max()
noise_u8 = (
    np.rint((noise_img-low)/(high-low)*255).astype(np.uint8)
    if high > low else np.zeros_like(spectrum, dtype=np.uint8)
)
out_path = "第4-5章实验/code/ex1/out/noise_space_format.tif"

tifffile.imwrite(out_path,noise_u8)

F_filtered = np.fft.ifftshift(F_filtered)


proc_img = np.fft.ifft2(F_filtered)

proc_img = np.abs(proc_img)
# show_histogram(proc_img,"processed img")

proc_img = np.clip(proc_img,0,255).astype(np.uint8)
# show_histogram(proc_img,"processed_img")

out_path = f"第4-5章实验/code/ex1/out/nocth_filter_cassini_{threhold}.tif"

tifffile.imwrite(out_path, proc_img)