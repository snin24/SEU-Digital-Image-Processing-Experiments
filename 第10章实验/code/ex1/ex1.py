import os
import cv2
import numpy as np

img = cv2.imread("images/ct_1.png", cv2.IMREAD_GRAYSCALE)
blur = cv2.GaussianBlur(img, (5, 5), 1.5)

circles = cv2.HoughCircles(
    blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
    param1=100, param2=28, minRadius=20, maxRadius=35
)

cx, cy, r = np.round(circles[0, 0]).astype(int)
print(f"圆心=({cx}, {cy}), 半径={r}")

out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
cv2.circle(out, (cx, cy), r, (0, 0, 255), 2)

os.makedirs("code/ex1/out", exist_ok=True)
cv2.imwrite("code/ex1/out/ct_vessel_detected.png", out)

img_crop = cv2.imread("images/ct_crop.png", cv2.IMREAD_GRAYSCALE)
blur_crop = cv2.GaussianBlur(img_crop, (5, 5), 1.5)

circles = cv2.HoughCircles(
    blur_crop, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
    param1=100, param2=28, minRadius=20, maxRadius=35
)

cx, cy, r = np.round(circles[0, 0]).astype(int)
print(f"圆心=({cx}, {cy}), 半径={r}")

out_crop = cv2.cvtColor(img_crop, cv2.COLOR_GRAY2BGR)
cv2.circle(out_crop, (cx, cy), r, (0, 0, 255), 2)

cv2.imwrite("code/ex1/out/ct_crop_vessel_detected.png", out_crop)