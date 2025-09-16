from PIL import Image
import numpy as np
import os
from tqdm import tqdm
import tifffile
import cv2
from natsort import natsorted

def split_image_with_tifffile(image_path, block_size=(224, 224)):
    """
    Splits the image into smaller blocks of the given size using tifffile.
    :param image_path: Path to the image file.
    :param block_size: Tuple indicating the size of each block.
    :return: List of numpy arrays representing the split blocks.
    """
    img = tifffile.imread(image_path)
    img_height, img_width = img.shape[:2]
    pad_height = block_size[0] - img_height % block_size[0]
    pad_width = block_size[1] - img_width % block_size[1]
    print(img.shape)
    img_padded = cv2.copyMakeBorder(img, 0, pad_height, 0, pad_width, cv2.BORDER_CONSTANT, value=0)
    print(img.shape)
    split_images = []
    for y in range(0, img_padded.shape[0], block_size[0]):
        for x in range(0, img_padded.shape[1], block_size[1]):
            block = img_padded[y:y+block_size[0], x:x+block_size[1]]
            split_images.append(block)
    return split_images

def save_split_images(images, save_dir, prefix=""):
    """
    Save the split images into a specified directory with a given prefix.
    :param images: List of numpy arrays (images).
    :param save_dir: Directory to save the images.
    :param prefix: Prefix for the file names.
    :return: None
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for i, img in enumerate(images):
        filename = f"{prefix}_img_{i}.tif"
        tifffile.imwrite(os.path.join(save_dir, filename), img)
        
original_image_path = './new datasets/Aerial Photos/HL/image_HL_2024/HL_aerial_2_7_c8.tif'  # Replace with the path to your original image
ground_truth_image_path = './new datasets/Aerial Photos/HL/gt_HL_2024/HL_aerial_2_7_ls.tif'  # Replace with the path to your ground truth image
slope_image_path = './new datasets/Aerial Photos/HL/slope_HL_2024/HL_aerial_2_7_slp.tif'  # Replace with the path to your slope image

original_images = split_image_with_tifffile(original_image_path)
ground_truth_images = split_image_with_tifffile(ground_truth_image_path)
slope_images = split_image_with_tifffile(slope_image_path)

save_split_images(original_images, './new datasets/Aerial Photos/HL/split_train_images', prefix="clip")
save_split_images(ground_truth_images, './new datasets/Aerial Photos/HL/split_gt_images', prefix="clip")
save_split_images(slope_images, './new datasets/Aerial Photos/HL/split_slp_images', prefix="clip")
print("Done_part1")

# train_with_neg = True
image_folder = './new datasets/Aerial Photos/HL/split_train_images'
label_folder = './new datasets/Aerial Photos/HL/split_gt_images'
slope_folder = './new datasets/Aerial Photos/HL/split_slp_images'

# if not train_with_neg:
#     positive_data_folder = '/storage/dataset/20220311/20220311_split/image/landslide/gt_more_278'
#     image_files = [f.split('.')[0] for f in os.listdir(positive_data_folder) if f.endswith('.tif')]
# else:
#     image_files = [f.split('.')[0] for f in os.listdir(label_folder) if f.endswith('.png')]

npy_root_folder = './data/Aerial Photos/HL'
npy_image_folder = os.path.join(npy_root_folder, 'imgs')
npy_mask_folder = os.path.join(npy_root_folder, 'masks')
npy_slope_folder = os.path.join(npy_root_folder, 'slope')

files = os.listdir(image_folder)
# files = natsorted(files)

os.makedirs(npy_root_folder, exist_ok=True)
os.makedirs(npy_image_folder, exist_ok=True)
os.makedirs(npy_mask_folder, exist_ok=True)
os.makedirs(npy_slope_folder, exist_ok=True)
train_all_file = []

for image_file in tqdm(files, desc="convert images to npy"):
    image_path = os.path.join(image_folder, image_file)
    # print(image_path)
    label_path = os.path.join(label_folder, image_file )
    # print(label_path)
    slope_path = os.path.join(slope_folder, image_file)

    if not os.path.exists(label_path):
        print(f'No label for {image_file}')
        continue
    else:
        train_all_file.append(image_file)

    image_np = tifffile.imread(image_path)
    # print(image_np.shape)
    label = Image.open(label_path)
    label_np = np.array(label)/ 255.0  #label數據normalization（一共兩類，0,1）
    # print(label_np.shape)
    # print(label_np.max())
    # empty_array = np.zeros((image_np.shape[0], image_np.shape[1], 1), dtype=np.float64)
    slope = tifffile.imread(slope_path)
    # print(slope.shape)
    

    
    slope = cv2.resize(slope, (image_np.shape[0], image_np.shape[1]), interpolation=cv2.INTER_NEAREST)
    # print(slope.max())
    if np.max(slope) != 0:
      slope = slope / np.max(slope)  # 有問題
    # print(slope.max())
    slope = slope[:, :, np.newaxis]
    # print(slope.shape)
    filename, _ = os.path.splitext(image_file)
    np.save(os.path.join(npy_image_folder, filename + '.npy'), image_np)
    np.save(os.path.join(npy_mask_folder, filename + '.npy'), label_np)
    np.save(os.path.join(npy_slope_folder, filename + '.npy'), slope)

train = train_all_file[:int(len(train_all_file) * 0.7)]
val = train_all_file[int(len(train_all_file) * 0.7):]
with open(os.path.join(npy_root_folder, 'train.txt'), 'w') as f:
    for t in train:
        f.write(t.split('.')[0] + '\n')
with open(os.path.join(npy_root_folder, 'test.txt'), 'w') as f:
    for v in val:
        f.write(v.split('.')[0] + '\n')
