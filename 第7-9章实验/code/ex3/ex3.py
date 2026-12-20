import os

import cv2
import numpy as np

img_1 = cv2.imread('images/charactor_01.png')

# kernel = cv2.getStructuringElement(cv2.MORPH_RECT,    (9, 9))   # 矩形
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))   # 椭圆(圆)
# kernel = cv2.getStructuringElement(cv2.MORPH_CROSS,   (3, 3))   # 十字

img_1_proc = cv2.erode(img_1,kernel,iterations=1)
img_1_proc = cv2.dilate(img_1_proc,kernel,iterations=1)

cv2.imwrite('code/ex3/out/character_1_proc.png',img_1_proc)

img_1_residual = cv2.absdiff(img_1,img_1_proc)
cv2.imwrite('code/ex3/out/character_1_residual.png',img_1_residual)

img_2 = cv2.imread('images/charactor_02.png')

kernel = cv2.getStructuringElement(cv2.MORPH_RECT,    (9, 9))   # 矩形
# kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))   # 椭圆(圆)
# kernel = cv2.getStructuringElement(cv2.MORPH_CROSS,   (3, 3))   # 十字

img_2_proc = cv2.dilate(img_2,kernel,iterations=1)
img_2_proc = cv2.erode(img_2_proc,kernel,iterations=1)

cv2.imwrite('code/ex3/out/character_2_proc.png',img_2_proc)
img_2_residual = cv2.absdiff(img_2_proc,img_2)
cv2.imwrite('code/ex3/out/character_2_residual.png',img_2_residual)