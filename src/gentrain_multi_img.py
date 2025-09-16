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
    # Read image and convert to the correct format
    img = tifffile.imread(image_path)
    
    # Convert to uint8 if not already
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    
    # Ensure 2D array
    if len(img.shape) > 2:
        img = img[:,:,0]  # Take first channel if multi-channel
    print("1:",img.shape)    
    # Convert to 3 channels by repeating the single channel
    img_3ch = np.stack([img] * 3, axis=-1)
        
    img_height, img_width = img_3ch.shape[:2]
    print("2:",img.shape)
    # Calculate padding
    pad_height = (block_size[0] - img_height % block_size[0]) % block_size[0]
    pad_width = (block_size[1] - img_width % block_size[1]) % block_size[1]
    print("3:",img.shape)
    # Apply padding
    if pad_height > 0 or pad_width > 0:
        img_padded = np.pad(img_3ch, ((0, pad_height), (0, pad_width), (0, 0)), mode='constant', constant_values=0)
    else:
        img_padded = img_3ch
    
    # Split into blocks
    split_images = []
    for y in range(0, img_padded.shape[0], block_size[0]):
        for x in range(0, img_padded.shape[1], block_size[1]):
            block = img_padded[y:y+block_size[0], x:x+block_size[1]]
            split_images.append(block)
    
    return split_images

def process_directory(original_dir, ground_truth_dir, slope_dir, output_base_dir):
    """
    Process all images from three directories and generate training data.
    """
    # Create output directories
    split_train_dir = os.path.join(output_base_dir, 'split_train_images')
    split_gt_dir = os.path.join(output_base_dir, 'split_gt_images')
    split_slp_dir = os.path.join(output_base_dir, 'split_slp_images')
    
    for dir_path in [split_train_dir, split_gt_dir, split_slp_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Get list of files from original directory
    original_files = [f for f in os.listdir(original_dir) if f.endswith('.tif')]
    
    for original_file in tqdm(original_files, desc="Processing images"):
        # Construct file paths
        original_path = os.path.join(original_dir, original_file)
        ground_truth_file = original_file.replace('_c8', '_ls')  # Adjust this pattern as needed
        slope_file = original_file.replace('_c8', '_slp')      # Adjust this pattern as needed
        
        ground_truth_path = os.path.join(ground_truth_dir, ground_truth_file)
        slope_path = os.path.join(slope_dir, slope_file)
        
        # Check if all corresponding files exist
        missing_files = [p for p in [original_path, ground_truth_path, slope_path] if not os.path.exists(p)]
        if missing_files:
            missing_files_names = [os.path.basename(p) for p in missing_files]
            print(f"Skipping {original_file} - missing files: {', '.join(missing_files_names)}")
            continue
        
        # Split images
        prefix = f"clip_{os.path.splitext(original_file)[0]}"
        original_splits = split_image_with_tifffile(original_path)
        ground_truth_splits = split_image_with_tifffile(ground_truth_path)
        slope_splits = split_image_with_tifffile(slope_path)
        
        # Save split images
        for i, (orig, gt, slp) in enumerate(zip(original_splits, ground_truth_splits, slope_splits)):
            tifffile.imwrite(os.path.join(split_train_dir, f"{prefix}_split_{i}.tif"), orig)
            tifffile.imwrite(os.path.join(split_gt_dir, f"{prefix}_split_{i}.tif"), gt[:,:,0])  # Save only one channel for GT
            tifffile.imwrite(os.path.join(split_slp_dir, f"{prefix}_split_{i}.tif"), slp[:,:,0])  # Save only one channel for slope
            
def convert_to_npy(split_base_dir, npy_base_dir):
    """
    Convert split images to NPY format and create train/test splits.
    """
    # Create NPY directories
    npy_dirs = {
        'root': npy_base_dir,
        'imgs': os.path.join(npy_base_dir, 'imgs'),
        'masks': os.path.join(npy_base_dir, 'masks'),
        'slope': os.path.join(npy_base_dir, 'slope')
    }
    
    for dir_path in npy_dirs.values():
        os.makedirs(dir_path, exist_ok=True)
    
    # Get list of files
    image_folder = os.path.join(split_base_dir, 'split_train_images')
    label_folder = os.path.join(split_base_dir, 'split_gt_images')
    slope_folder = os.path.join(split_base_dir, 'split_slp_images')
    
    files = os.listdir(image_folder)
    train_all_file = []
    
    for image_file in tqdm(files, desc="Converting to NPY"):
        image_path = os.path.join(image_folder, image_file)
        label_path = os.path.join(label_folder, image_file)
        slope_path = os.path.join(slope_folder, image_file)
        
        if not os.path.exists(label_path):
            print(f'No label for {image_file}')
            continue
            
        train_all_file.append(image_file)
        
        # Process images
        image_np = tifffile.imread(image_path)
        
        # Ensure image is 3 channel
        if len(image_np.shape) == 2:
            image_np = np.stack([image_np] * 3, axis=-1)
        
        # Process ground truth and slope
        label = tifffile.imread(label_path)
        label_np = np.array(label) / 255.0
        
        slope = tifffile.imread(slope_path)
        slope = cv2.resize(slope, (image_np.shape[1], image_np.shape[0]), interpolation=cv2.INTER_NEAREST)
        if np.max(slope) != 0:
            slope = slope / np.max(slope)
        slope = slope[:, :, np.newaxis] if len(slope.shape) == 2 else slope
        
        # Save NPY files
        filename, _ = os.path.splitext(image_file)
        np.save(os.path.join(npy_dirs['imgs'], filename + '.npy'), image_np)
        np.save(os.path.join(npy_dirs['masks'], filename + '.npy'), label_np)
        np.save(os.path.join(npy_dirs['slope'], filename + '.npy'), slope)
    
    # Create train/test splits
    train = train_all_file[:int(len(train_all_file) * 0.7)]
    val = train_all_file[int(len(train_all_file) * 0.7):]
    
    for split_name, split_data in [('train.txt', train), ('test.txt', val)]:
        with open(os.path.join(npy_dirs['root'], split_name), 'w') as f:
            for item in split_data:
                f.write(item.split('.')[0] + '\n')

def main():
    # Define your directories
    original_dir = './new datasets/Aerial Photos/HL/image'       # 原始影像資料夾目錄
    ground_truth_dir = './new datasets/Aerial Photos/HL/gt'      # ground truth圖片資料夾目錄
    slope_dir = './new datasets/Aerial Photos/HL/slope'                    # 坡度圖片資料夾目錄
    
    output_base_dir = './new datasets/Aerial Photos/HL'                    # 一階段小圖片輸出資料夾目錄(與上述資料夾同一層即可)   
    npy_base_dir = './data/Aerial Photos/HL'                               # NPY資料夾目錄(最後的訓練資料) 請選在data資料夾下
    
    # Process all images in directories
    process_directory(original_dir, ground_truth_dir, slope_dir, output_base_dir)
    print("Done splitting images")
    
    # Convert to NPY format
    convert_to_npy(output_base_dir, npy_base_dir)
    print("Done converting to NPY")

if __name__ == "__main__":
    main()






    