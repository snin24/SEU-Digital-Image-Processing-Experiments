import os

import cv2
import numpy as np

img_1 = cv2.imread('images/charactor_01.png')

# kernel = cv2.getStructuringElement(cv2.MORPH_RECT,    (9, 9))   # 矩形
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))   # 椭圆(圆)
# kernel = cv2.getStructuringElement(cv2.MORPH_CROSS,   (3, 3))   # 十字

img_1_erode = cv2.erode(img_1,kernel,iterations=1)
img_1_proc = cv2.dilate(img_1_erode,kernel,iterations=1)
cv2.imwrite('code/ex3/out/character_1_erode.png',img_1_erode)

cv2.imwrite('code/ex3/out/character_1_proc.png',img_1_proc)

img_1_residual = cv2.absdiff(img_1,img_1_proc)
cv2.imwrite('code/ex3/out/character_1_residual.png',img_1_residual)

img_2 = cv2.imread('images/charactor_02.png')

kernel = cv2.getStructuringElement(cv2.MORPH_RECT,    (9, 9))   # 矩形
# kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))   # 椭圆(圆)
# kernel = cv2.getStructuringElement(cv2.MORPH_CROSS,   (3, 3))   # 十字

img_2_dilate = cv2.dilate(img_2,kernel,iterations=1)
img_2_proc = cv2.erode(img_2_dilate,kernel,iterations=1)
cv2.imwrite('code/ex3/out/character_2_dilate.png',img_2_dilate)

cv2.imwrite('code/ex3/out/character_2_proc.png',img_2_proc)
img_2_residual = cv2.absdiff(img_2_proc,img_2)
cv2.imwrite('code/ex3/out/character_2_residual.png',img_2_residual)


### 不同大小、形状的结构元素对比

os.makedirs('code/ex3/out/se', exist_ok=True)
shapes = {'rect': cv2.MORPH_RECT, 'ellipse': cv2.MORPH_ELLIPSE, 'cross': cv2.MORPH_CROSS}

for shape in shapes:
    for size in [3, 5, 9, 15]:
        k = cv2.getStructuringElement(shapes[shape], (size, size))
        opened = cv2.dilate(cv2.erode(img_1, k), k)    # 开运算
        closed = cv2.erode(cv2.dilate(img_2, k), k)    # 闭运算
        cv2.imwrite(f'code/ex3/out/se/open-{shape}-{size}.png', opened)
        cv2.imwrite(f'code/ex3/out/se/close-{shape}-{size}.png', closed)