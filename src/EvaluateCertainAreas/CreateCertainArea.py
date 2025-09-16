import cv2
import numpy as np

# 讀取二元圖像
image = cv2.imread('./TDO/0_target.png', cv2.IMREAD_GRAYSCALE)
image2 = cv2.imread('./TDO/0_pred.png', cv2.IMREAD_GRAYSCALE)
# 查找圖像中的輪廓
contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours2, _ = cv2.findContours(image2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# 指定最小面積閾值
min_area = [1000]

for i in range(len(min_area)):
    filtered_contours = []
    filtered_contours2 = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area[i]:
            filtered_contours.append(contour)
            
    for contour in contours2:
        area = cv2.contourArea(contour)
        if area >= min_area[i]:
            filtered_contours2.append(contour)

    # 創建一個新的二元圖像，只包含大於或等於特定面積的區域
    result_image = np.zeros_like(image)
    result_image2 = np.zeros_like(image2)
    cv2.drawContours(result_image, filtered_contours, -1, 255, thickness=cv2.FILLED)
    cv2.drawContours(result_image2, filtered_contours2, -1, 255, thickness=cv2.FILLED)

    # 保存處理後的圖像
    cv2.imwrite('./TDO/gt'+str(int(min_area[i]*2.5))+'.png', result_image)
    cv2.imwrite('./TDO/pre'+str(int(min_area[i]*2.5))+'.png', result_image2)