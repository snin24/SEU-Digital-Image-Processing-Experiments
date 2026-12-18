import cv2
import numpy as np

img = cv2.imread('images/patient_xray.png')
logo = cv2.imread('images/patient_no.png')

h, w = img.shape[:2]
lh, lw = logo.shape[:2]

logo_full = np.zeros_like(img)
y0, x0 = (h - lh) // 2, (w - lw) // 2
logo_full[y0+400:y0 + lh+400, x0:x0 + lw] = logo

alpha = 0.1

logoed_img = (1-alpha)*img+alpha*logo_full

logoed_img = np.clip(logoed_img,0,255).astype(np.uint8)

cv2.imwrite(f'code/ex2/out/logoed-img-{alpha}.png',logoed_img)


### 不可见水印 (LSB)

w = (logo_full > 50).astype(np.uint8)            # 水印二值化: 文字为1, 背景为0

lsb_img = (img & 0xFE) | w                       # 嵌入: 最低位清零后写入水印
cv2.imwrite('code/ex2/out/lsb-img.png', lsb_img) # 必须存为无损格式(png)

extracted = (lsb_img & 1) * 255                  # 提取: 取最低位平面
cv2.imwrite('code/ex2/out/lsb-extracted.png', extracted)