import os
import numpy as np
import tifffile
import cv2
from tqdm import tqdm
import random

# =====================================
# 裁切影像的函式
# =====================================
# def split_image_array(img, block_size=(224, 224)):
#     img_height, img_width = img.shape[:2]
#     pad_height = block_size[0] - img_height % block_size[0] if img_height % block_size[0] != 0 else 0
#     pad_width = block_size[1] - img_width % block_size[1] if img_width % block_size[1] != 0 else 0
#     img_padded = cv2.copyMakeBorder(img, 0, pad_height, 0, pad_width, cv2.BORDER_CONSTANT, value=0)
    
#     split_images = []
#     for y in range(0, img_padded.shape[0], block_size[0]):
#         for x in range(0, img_padded.shape[1], block_size[1]):
#             block = img_padded[y:y+block_size[0], x:x+block_size[1]]
#             split_images.append(block)
#     return split_images

# # =====================================
# # 儲存 tif 影像
# # =====================================
# def save_split_images(images, save_dir, base_name, prefix=""):
#     os.makedirs(save_dir, exist_ok=True)
#     for i, img in enumerate(images):
#         filename = f"{prefix}_{base_name}_img_{i}.tif"
#         tifffile.imwrite(os.path.join(save_dir, filename), img)

# # =====================================
# # 儲存 npy 影像
# # =====================================
# def save_split_npy(images, save_dir, base_name, prefix=""):
#     os.makedirs(save_dir, exist_ok=True)
#     for i, img in enumerate(images):
#         filename = f"{prefix}_{base_name}_img_{i}.npy"
#         np.save(os.path.join(save_dir, filename), img)

# # =====================================
# # 資料夾路徑設定
# # =====================================
# original_dir = '../nas/new datasets/Aerial Photos/HL/image'
# gt_dir = '../nas/new datasets/Aerial Photos/HL/gt'
# slope_dir = '../nas/new datasets/Aerial Photos/HL/slope'

# output_img_tif = '../nas/new datasets/Aerial Photos/HL/split_train_images'
# output_gt_tif = '../nas/new datasets/Aerial Photos/HL/split_gt_images'
# output_slope_tif = '../nas/new datasets/Aerial Photos/HL/split_slp_images'

# output_img_npy = '../nas/data/Aerial Photos/HL/imgs'
# output_gt_npy = '../nas/data/Aerial Photos/HL/masks'
# output_slope_npy = '../nas/data/Aerial Photos/HL/slope'

# block_size = (224, 224)

# # =====================================
# # 開始處理每張原圖
# # =====================================
# all_files = sorted([f for f in os.listdir(original_dir) if f.endswith('.tif')])

# for filename in tqdm(all_files, desc="Processing all images"):
#     # base_name = os.path.splitext(filename)[0]
#     base_prefix = filename.replace('_c8.tif', '')  # 例如 HL_aerial_2_7
    
#     # 讀取原圖 / GT / Slope
#     # img_path = os.path.join(original_dir, filename)
#     # gt_path = os.path.join(gt_dir, filename)
#     # slope_path = os.path.join(slope_dir, filename)
#     img_path = os.path.join(original_dir, f"{base_prefix}_c8.tif")
#     gt_path = os.path.join(gt_dir, f"{base_prefix}_ls.tif")
#     slope_path = os.path.join(slope_dir, f"{base_prefix}_slp.tif")

#     if not (os.path.exists(gt_path) and os.path.exists(slope_path)):
#         print(f"⚠️ 跳過：{filename}（缺少 GT 或 slope）")
#         continue

#     img = tifffile.imread(img_path)
#     gt = tifffile.imread(gt_path)
#     slope = tifffile.imread(slope_path)

#     # 正常化 slope（防止全部為 0）
#     if slope.max() > 0:
#         slope = slope / slope.max()
#     slope = slope.astype(np.float32)

#     # Clip
#     img_clips = split_image_array(img, block_size)
#     gt_clips = split_image_array(gt, block_size)
#     slope_clips = split_image_array(slope, block_size)

#     # 加上 axis，如果是單通道
#     slope_clips = [s[:, :, np.newaxis] if len(s.shape) == 2 else s for s in slope_clips]
#     gt_clips = [g / 255.0 for g in gt_clips]  # Normalize label

#     # 儲存成 .tif
#     save_split_images(img_clips, output_img_tif, base_prefix, prefix="clip")
#     save_split_images(gt_clips, output_gt_tif, base_prefix, prefix="clip")
#     save_split_images(slope_clips, output_slope_tif, base_prefix, prefix="clip")

#     # 儲存成 .npy
#     save_split_npy(img_clips, output_img_npy, base_prefix, prefix="clip")
#     save_split_npy(gt_clips, output_gt_npy, base_prefix, prefix="clip")
#     save_split_npy(slope_clips, output_slope_npy, base_prefix, prefix="clip")

# print("✅ 所有裁切與儲存處理完畢！")

npy_root_folder = '../nas/data/Aerial Photos/HL'  # 根據你的設定

# 取得所有 img 資料夾中的 .npy 檔案名稱（不含副檔名）
train_all_file = sorted([
    f for f in os.listdir(os.path.join(npy_root_folder, 'imgs')) if f.endswith('.npy')
])

# Cause multi-images, make sure won't all fall(whole tif) in validation set => 8_8就是如此，才那麼差
random.seed(42)
random.shuffle(train_all_file)

# 切分為 70% train / 30% test
split_index = int(len(train_all_file) * 0.7)
train = train_all_file[:split_index]
val = train_all_file[split_index:]

# 寫入 train.txt
with open(os.path.join(npy_root_folder, 'train.txt'), 'w') as f:
    for t in train:
        f.write(t.replace('.npy', '') + '\n')

# 寫入 test.txt
with open(os.path.join(npy_root_folder, 'validate.txt'), 'w') as f:
    for v in val:
        f.write(v.replace('.npy', '') + '\n')

print("📄 train.txt 與 validate.txt 已產生！")