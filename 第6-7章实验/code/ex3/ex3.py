from pathlib import Path
import cv2
import numpy as np
import pywt




img = cv2.imread("images/Fig0723(a).tif",cv2.IMREAD_GRAYSCALE)


cA1,(cH1,cV1,cD1) = pywt.dwt2(img,'sym4')

horizon_1_edges = pywt.idwt2((np.zeros_like(cA1), (cH1, np.zeros_like(cV1), cD1)), 'sym4')

vertical_1_edges = pywt.idwt2((np.zeros_like(cA1),(np.zeros_like(cH1),cV1,cD1)),'sym4')

cA2,(cH2,cV2,cD2) = pywt.dwt2(cA1,'sym4')

cA1_new = pywt.idwt2((np.zeros_like(cA2), (cH2, np.zeros_like(cV2), cD2)), 'sym4')
cA1_new = cA1_new[:cH1.shape[0], :cH1.shape[1]]
horizon_2_edges = pywt.idwt2((cA1_new, (cH1, np.zeros_like(cV1), cD1)), 'sym4')

cA1_new = pywt.idwt2((np.zeros_like(cA2), (np.zeros_like(cH2), cV2, cD2)), 'sym4')
cA1_new = cA1_new[:cH1.shape[0], :cH1.shape[1]]
vertical_2_edges = pywt.idwt2((cA1_new, (np.zeros_like(cH1), cV1, cD1)), 'sym4')

vertical_1_edges_show = cv2.normalize(vertical_1_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite("code/ex3/out/vertical_1.png", vertical_1_edges_show)

horizon_1_edges_show = cv2.normalize(horizon_1_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite("code/ex3/out/horizonal_1.png", horizon_1_edges_show)

vertical_2_edges_show = cv2.normalize(vertical_2_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite("code/ex3/out/vertical_2.png", vertical_2_edges_show)

horizon_2_edges_show = cv2.normalize(horizon_2_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite("code/ex3/out/horizonal_2.png", horizon_2_edges_show)

