import cv2
import pywt 
import numpy as np
import matplotlib.pyplot as plt


def plot_hist(arr, bins=100):
    plt.hist(np.asarray(arr).ravel(), bins=bins)
    plt.show()


img = cv2.imread("images/Fig0726(a).tif",cv2.IMREAD_UNCHANGED)

### 小波变换降噪

coeffs = pywt.wavedec2(img,'db4',level=3)

cA = coeffs[0]
# plot_hist(coeffs[0])
# plot_hist(coeffs[1][0])
# plot_hist(coeffs[1][1])
# plot_hist(coeffs[1][2])

threshold = 30
# for i in range(1,4):
#     cH,cV,cD = coeffs[i]
#     cH[np.abs(cH)<threshold]=0
#     cV[np.abs(cV)<threshold]=0
#     cD[np.abs(cD)<threshold]=0

#     cA = pywt.idwt2((cA,(cH,cV,cD)),'db4')

# img_dwt = cA

coeffs_thresh = [coeffs[0]] + [
    tuple(pywt.threshold(sub, threshold, mode='hard') for sub in detail)
    for detail in coeffs[1:]
]
img_dwt = pywt.waverec2(coeffs_thresh, 'db4')[:img.shape[0], :img.shape[1]]
    


img_dwt = np.clip(img_dwt,0,255).astype(np.uint8)
cv2.imwrite(f'code/ex1/out/dwt2-proc-img-db4-{threshold}.png',img_dwt)


### 空间滤波

img_mean      = cv2.blur(img, (5, 5))
img_gaussian  = cv2.GaussianBlur(img, (5, 5), sigmaX=1.5, sigmaY=1.5)
img_median    = cv2.medianBlur(img, 5)
img_bilateral = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

cv2.imwrite('code/ex1/out/spatial-mean-5.png',        img_mean)
cv2.imwrite('code/ex1/out/spatial-gaussian-5.png',    img_gaussian)
cv2.imwrite('code/ex1/out/spatial-median-5.png',      img_median)
cv2.imwrite('code/ex1/out/spatial-bilateral-9.png',   img_bilateral)