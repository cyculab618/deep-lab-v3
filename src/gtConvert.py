import tifffile 
import numpy as np
import os

folder_path = './new datasets/Aerial Photos/HL/gt_HL_2024/'

tif_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.tif')]

for file_name in tif_files:
    file_path = os.path.join(folder_path, file_name)
    print(file_path)

    try:
        # 讀取影像
        img = tifffile.imread(file_path)

        # 黑白反轉
        if img.dtype == np.uint8 and np.max(img) > 1:
            print("case 0")
            inverted_img = 255 - img
        elif np.max(img) == 1:
            print("case 1")
            inverted_img = 1 - img
        else:
            print(f"[跳過] {file_name}: 格式不符合黑白圖")
            continue

        # 覆蓋寫入
        tifffile.imwrite(file_path, inverted_img)
        print(f"[完成] 已處理：{file_name}")

    except Exception as e:
        print(f"[錯誤] 無法處理 {file_name}: {e}")