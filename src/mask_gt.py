import os
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import numpy as np
Image.MAX_IMAGE_PIXELS = None
import argparse
import tifffile as tf
parser = argparse.ArgumentParser(description='')
parser.add_argument('--decide_num', type=int, help='decide number for pseudo mask', default=3)
args = parser.parse_args()

def get_text_width(font, text):
    """Calculate the width of the text."""
    return font.getsize(text)[0]

def rgb_handel(mask_img):
    # Convert to numpy array
    image_arr = 255 * np.array(mask_img)

    # 尋找像素值為[128, 0, 0]的索引
    indices = np.where((image_arr == [128, 0, 0]).all(axis=2))

    # 將該區域的像素值變為[255, 255, 255]
    image_arr[indices] = [255, 255, 255]

    # 提取第一個通道的數值
    single_channel_array = image_arr[:, :, 0]

    return single_channel_array

def apply_mask(mask, ground_truth_arr, segmentation_result_arr):
    """根據 Mask 過濾 Ground Truth 和預測結果"""
    masked_ground_truth = np.where(mask > 0, ground_truth_arr, 0)
    masked_segmentation_result = np.where(mask > 0, segmentation_result_arr, 0)
    
    return masked_ground_truth, masked_segmentation_result

def compare_masks(ground_truth_file, segmentation_result_file, mask_file, rgb_mode):
    # 讀取 Ground Truth、預測結果和 Mask 圖片
    ground_truth = tf.imread(ground_truth_file)
    segmentation_result = tf.imread(segmentation_result_file)
    mask = tf.imread(mask_file)  # 讀取 Mask 圖片為灰階

    if mask.ndim == 3:
        mask = mask[:, :, 0]
        
    ground_truth_arr = np.array(ground_truth)
    ground_truth_arr[ground_truth_arr > 0] = 255
    ground_truth_arr = ground_truth_arr * 255

    if rgb_mode:
        segmentation_result_arr = rgb_handel(segmentation_result)
    else:
        segmentation_result_arr = 255 * np.array(segmentation_result)

    mask_arr = np.array(mask)

    # 根據 Mask 過濾 Ground Truth 和預測結果
    masked_ground_truth, masked_segmentation_result = apply_mask(mask_arr, ground_truth_arr, segmentation_result_arr)

    # 計算 TP, TN, FP, FN
    true_positive = np.logical_and(masked_ground_truth > 0, masked_segmentation_result > 0)
    true_negative = np.logical_and(masked_ground_truth == 0, masked_segmentation_result == 0)
    false_positive = np.logical_and(masked_ground_truth == 0, masked_segmentation_result > 0)
    false_negative = np.logical_and(masked_ground_truth > 0, masked_segmentation_result == 0)

    # 生成比較圖片
    comparison_image = np.zeros((*masked_ground_truth.shape, 3), dtype=np.uint8)
    comparison_image[true_positive] = (255, 255, 255)  # True Positive: 白色
    comparison_image[true_negative] = (0, 0, 0)        # True Negative: 黑色
    comparison_image[false_positive] = (255, 0, 0)     # False Positive: 紅色
    comparison_image[false_negative] = (0, 0, 255)     # False Negative: 藍色

    # 計算混淆矩陣元素的數量
    tp = np.sum(true_positive, dtype=np.uint32)
    tn = np.sum(true_negative, dtype=np.uint32)
    fp = np.sum(false_positive, dtype=np.uint32)
    fn = np.sum(false_negative, dtype=np.uint32)

    return comparison_image, (tp, tn, fp, fn)

file_name = '20240717_weaktr'
ground_truth_file = './compare_result/20240717_weaktr/20240717_ls.tif'
predict_result_file = './compare_result/20240717_weaktr/20240717_8bit_withslp_padding.tif'
mask_file = './compare_result/20240717_weaktr/20240717_mask.tif'     # 加入 Mask 文件
rgb_mode = False

# 比較結果
comparison_image_arr, (tp_count, tn_count, fp_count, fn_count) = compare_masks(
                ground_truth_file, predict_result_file, mask_file, rgb_mode)

# 計算 Precision, Recall, F1 Score, mIoU
if (tp_count + fp_count) != 0:
    precision = tp_count / (tp_count + fp_count)
else:
    precision = 0

if (tp_count + fn_count) != 0:
    recall = tp_count / (tp_count + fn_count)
else:
    recall = 0

if tp_count + fp_count + fn_count != 0:
    mIoU = tp_count / (tp_count + fp_count + fn_count)
else:
    mIoU = 0

# F1 分數
if (precision + recall) != 0:
    f1_score = 2 * (precision * recall) / (precision + recall)
else:
    f1_score = 0

# 輸出結果
print(f"file_name: {file_name}")
print(f"confusion_matrix：\nTP：{tp_count}\nFP：{fp_count}\nFN：{fn_count}\nTN：{tn_count}")
print(f"Precision: {precision * 100:.2f} %")
print(f"Recall: {recall * 100:.2f} %")
print(f"F1 Score: {f1_score * 100:.2f} %")
print(f"mIoU: {mIoU * 100:.2f} %")

# 確保目錄存在
save_path = './compare_result/20240717_weaktr'
if not os.path.exists(save_path):
    os.makedirs(save_path)

# 保存結果到文本文件
with open(f'{save_path}/{file_name}.txt', 'w') as f:
    f.write(f"confusion_matrix：\nTP：{tp_count}\nFP：{fp_count}\nFN：{fn_count}\nTN：{tn_count}\n")
    f.write(f"Precision: {precision * 100:.2f} %\n")
    f.write(f"Recall: {recall * 100:.2f} %\n")
    f.write(f"F1 Score: {f1_score * 100:.2f} %\n")
    f.write(f"mIoU: {mIoU * 100:.2f} %\n")

# 保存比較結果圖像
tf.imwrite(f'{save_path}/{file_name}.tif', comparison_image_arr)
