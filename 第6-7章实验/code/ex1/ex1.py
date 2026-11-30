import cv2
import numpy as np

img = cv2.imdecode(np.fromfile("images/strawberries_fullcolor.tif", dtype=np.uint8), cv2.IMREAD_COLOR)

# 转换到HSV色彩空间（更适合颜色分割）
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 仅用HSV阈值筛选（inRange），不做形态学等后处理。
# 调参依据（对全图做HSV直方图统计 + 对干扰区域采样）：
#  - 红色果肉跨0°，分H 0-14（亮橙红）和H 160-180（深红）两段；
#  - 右下角咖啡杯沿与碗沿是暗红棕色(H≈172-179, S≈80-165)，
#    与草莓暗部色调重叠，只有饱和度更低——故深红段S下限取175将其排除；
#  - 杯沿亮部高光为H 8-14, S 186-197, V 141-167，
#    故亮橙红段除S>=185外再加V>=170，把这段较暗的高光排除；
#  - 萼片实际为黄绿色(H 23-28, S 152-185)，取H 23-38、S>=155；
#    餐巾暖色阴影(H 18-19)和杯沿黄色高光(H 21-22)因此都被排除；
#  - 两条"补充"区间用更宽松的S、更严格的V找回高亮果肉，
#    杯沿没有这么亮的像素，不会被引入。

# 红色果肉掩码
mask_red = (
    cv2.inRange(hsv, np.array([0, 185, 170]), np.array([14, 255, 255]))   |  # 亮橙红果肉
    cv2.inRange(hsv, np.array([160, 175, 30]), np.array([180, 255, 255])) |  # 深红果肉/阴影
    cv2.inRange(hsv, np.array([160, 120, 150]), np.array([180, 255, 255]))   # 较亮深红补充
)

# 绿色（黄绿色萼片）掩码
mask_green = cv2.inRange(hsv, np.array([23, 80, 60]), np.array([38, 255, 255]))

# 合并掩码
mask = mask_red | mask_green

# 应用掩码提取草莓
result_red = cv2.bitwise_and(img, img, mask=mask_red)
result_green = cv2.bitwise_and(img, img, mask=mask_green)
result = cv2.bitwise_and(img, img, mask=mask)

# cv2.imshow("Original", img)
# cv2.imshow("Mask Red", mask_red)
# cv2.imshow("Mask Green", mask_green)
# cv2.imshow("Mask", mask)
# cv2.imshow("Extracted", result)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

cv2.imwrite("code/ex1/out/mask_red.png", mask_red)
cv2.imwrite("code/ex1/out/mask_green.png", mask_green)
cv2.imwrite("code/ex1/out/mask.png", mask)
cv2.imwrite("code/ex1/out/result_red.png", result_red)
cv2.imwrite("code/ex1/out/result_green.png", result_green)
cv2.imwrite("code/ex1/out/result.png", result)
