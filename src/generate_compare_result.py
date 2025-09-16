import os
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import numpy as np
Image.MAX_IMAGE_PIXELS = None
import argparse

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


def compare_masks(ground_truth_file, segmentation_result_file, rgb_mode):
    # Comparison logic as provided
    ground_truth = Image.open(ground_truth_file)
    segmentation_result = Image.open(segmentation_result_file)

    ground_truth_arr = np.array(ground_truth)
    ground_truth_arr[ground_truth_arr > 0] = 255
    ground_truth_arr = ground_truth_arr * 255

    # ground_truth_arr = 255 * np.array(ground_truth).astype('uint8')
    if rgb_mode:
        segmentation_result_arr = rgb_handel(segmentation_result)
    else:
        segmentation_result_arr = 255 * np.array(segmentation_result)

    # Calculate comparison results
    true_positive = np.logical_and(ground_truth_arr > 0, segmentation_result_arr > 0)
    true_negative = np.logical_and(ground_truth_arr == 0, segmentation_result_arr == 0)
    false_positive = np.logical_and(ground_truth_arr == 0, segmentation_result_arr > 0)
    false_negative = np.logical_and(ground_truth_arr > 0, segmentation_result_arr == 0)

    comparison_image = np.zeros((*ground_truth_arr.shape, 3), dtype=np.uint8)
    comparison_image[true_positive] = (255, 255, 255)
    comparison_image[true_negative] = (0, 0, 0)
    comparison_image[false_positive] = (255, 0, 0)
    comparison_image[false_negative] = (0, 0, 255)

    # 計算混淆矩陣元素的數量
    tp = np.sum(true_positive, dtype=np.uint32)
    tn = np.sum(true_negative, dtype=np.uint32)
    fp = np.sum(false_positive, dtype=np.uint32)
    fn = np.sum(false_negative, dtype=np.uint32)

    return comparison_image, (tp, tn, fp, fn)

file_name = 'compare_HL'                            # Replace with the name of your file
ground_truth_file = '../nas/new datasets/Aerial Photos/frd/gt/HL_aerial_3_7_ls.tif'         # Replace with the path to your ground truth image
predict_result_file = '../nas/FULL_test/Aerial Photos/frd/3_7/HL_aerial_3_7_c8_pred.tif'    # Replace with the path to your prediction result image
rgb_mode = False
comparison_image_arr, (tp_count, tn_count, fp_count, fn_count) = (
                compare_masks(ground_truth_file, predict_result_file, rgb_mode))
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

print(f"file_name: {file_name}")
print(f"confusion_matrix：\nTP：{tp_count}\nFP：{fp_count}\nFN：{fn_count}\nTN：{tn_count}")
print(f"Precision: {precision * 100} %")
print(f"Recall: {recall * 100} %")
print(f"F1 Score: {(2 * (precision * recall) / (precision + recall)) * 100} %")
print(f"mIoU: {mIoU * 100} %")

# 確保目錄存在
save_path = '../nas/compare_result/Aerial Photos/frd/3_7/8_7'                       # Replace with the path to save the result
if not os.path.exists(save_path):
    os.makedirs(save_path)
    

with open(f'{save_path}/{file_name}.txt', 'w') as f:
    f.write(f"confusion_matrix：\nTP：{tp_count}\nFP：{fp_count}\nFN：{fn_count}\nTN：{tn_count}\n")
    f.write(f"Precision: {precision * 100} %\n")
    f.write(f"Recall: {recall * 100} %\n")
    f.write(f"F1 Score: {(2 * (precision * recall) / (precision + recall)) * 100} %\n")
    f.write(f"mIoU: {mIoU * 100} %\n")
comparison_image = Image.fromarray(comparison_image_arr)
comparison_image.save(f'{save_path}/{file_name}.tif')
