import cv2
import numpy as np

def public_proc(img):
    hist = np.bincount(img.ravel(),minlength=256)
    p = hist.astype(np.float64)/img.size

    bins = np.arange(256,dtype=np.float64)
    m_g = float(np.sum(bins*p))

    sigma_G  = float(np.sum(((bins-m_g)**2)*p))
    P_k = np.cumsum(p)
    M =  np.cumsum(bins*p)

    return p,m_g,sigma_G,P_k,M



def single_threshold_otsu(img,name=""):
    p,m_g,sigma_G,P_k,M =  public_proc(img)

    valid = (P_k > 0) & (P_k < 1)
    sigma_B = np.zeros(256, dtype=np.float64)
    sigma_B[valid] = (m_g * P_k[valid] - M[valid]) ** 2 / (P_k[valid] * (1 - P_k[valid]))
    threshold = int(np.argmax(sigma_B))

    eta = round(sigma_B[threshold]/sigma_G,4)
    result_img = np.zeros_like(img)
    result_img[img>threshold] = 255

    result_img = result_img.astype(np.uint8)
    cv2.imwrite(f"code/ex2/out/single_threshold_{name}_eta={eta}.png",result_img)

def double_threshold_otsu(img,name=""):
    p,m_g,sigma_G,P_k,M =  public_proc(img)

    max_sigma = 0
    th_1,th_2 = 0,0
    for k_1 in range(0,254):
        P_1= P_k[k_1]
        P_2 = P_k[k_1+1:255]-P_k[k_1]
        P_3 = 1 - P_k[k_1+1:255]
        valid = (P_2 > 0) & (P_3 > 0)
        if P_1 <= 0:
            continue   
        if not np.any(valid):
            continue

        m_1  = M[k_1]/P_1
        m_2 = (M[k_1+1:255]-M[k_1])/P_2
        m_3 = (m_g-M[k_1+1:255])/P_3

        sigma_B  = P_1*(m_1-m_g)**2+P_2*(m_2-m_g)**2+P_3*(m_3-m_g)**2
        k_2 = int(np.argmax(sigma_B))
        temp_max = np.max(sigma_B)
        if temp_max>max_sigma:
            max_sigma=temp_max
            th_1 = k_1
            th_2 = k_2

    eta = round(max_sigma/sigma_G,4)

    result_img = np.zeros_like(img)
    result_img[(img<=th_2) & (img>th_1)] = 128
    result_img[img>=th_2] = 255 

    result_img = result_img.astype(np.uint8)
    cv2.imwrite(f"code/ex2/out/double_threshold_{name}_eta={eta}.png",result_img)


img = cv2.imread("images/Fig1043(a)(yeast_USC).tif")

single_threshold_otsu(img)
double_threshold_otsu(img)