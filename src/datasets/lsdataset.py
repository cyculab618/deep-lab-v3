import os
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from PIL import Image
from torch.utils.data import Dataset


class Synapse_dataset(Dataset):
    def __init__(self, base_dir,  split, transform=None):
        #base_dir 為分割的數據集所在的路徑
        #split 為選擇的訓練集还是測試集
        self.transform = transform  # using transform in torch!
        self.split = split
        self.sample_list = open(os.path.join(base_dir, self.split+'.txt')).readlines()
        self.img_dir = os.path.join(base_dir,'imgs')
        self.mask_dir = os.path.join(base_dir, 'masks')
        self.slope_dir = os.path.join(base_dir, 'slope')
        self.transform = transform

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):

        slice_name = self.sample_list[idx].strip('\n')
        img_path = os.path.join(self.img_dir, slice_name+'.npy')
        mask_path = os.path.join(self.mask_dir, slice_name + '.npy')
        slope_path = os.path.join(self.slope_dir, slice_name + '.npy')
        image = np.load(img_path)
        image = Image.fromarray(image)
        label = np.load(mask_path)
        label =Image.fromarray(label)
        slope = (np.load(slope_path)[:,:,0]*255).astype(np.uint8)
        slope = Image.fromarray(slope)

        image, label,slope = self.transform(image, label,slope)
        slope = slope-0.5

        return torch.cat([image,slope],dim=0),label

    @classmethod
    def decode_target(cls, mask):
        """decode semantic mask to RGB image"""
        return cls.cmap[mask]

class Synapse_dataset_test(Dataset):
    def __init__(self, base_dir,  split, transform=None):
        #base_dir 為分割的數據集所在的路徑
        #split 為選擇的訓練集还是測試集
        self.transform = transform  # using transform in torch!
        self.split = split
        self.sample_list = open(os.path.join(base_dir, self.split+'.txt')).readlines()
        self.transform = transform
        self.base_dir=base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):

        slice_name = self.sample_list[idx].strip('\n')
        img_path = os.path.join(self.base_dir, 'input_'+slice_name+'.npy')
        mask_path = os.path.join(self.base_dir, 'label_'+slice_name+'.npy')
        slope_path = os.path.join(self.base_dir, 'slope_'+slice_name+'.npy')
        # imask_path = os.path.join(self.base_dir, 'mask_' + slice_name + '.npy')
        image = np.load(img_path)
        image = Image.fromarray(image)
        label = np.load(mask_path)
        label =Image.fromarray(label)
        slope = (np.load(slope_path)[:,:,0]*255).astype(np.uint8)
        slope = Image.fromarray(slope)

        # mask = np.load(imask_path)[:,:,0]

        image, label,slope = self.transform(image, label,slope)
        slope = slope-0.5

        return torch.cat([image,slope],dim=0),label

    @classmethod
    def decode_target(cls, mask):
        """decode semantic mask to RGB image"""
        return cls.cmap[mask]

class Synapse_dataset_test1(Dataset):
    def __init__(self, base_dir,  split, transform=None):
        #base_dir 為分割的數據集所在的路徑
        #split 為選擇的訓練集還是測試集
        self.transform = transform  # using transform in torch!
        self.split = split
        self.sample_list = open(os.path.join(base_dir, self.split+'.txt')).readlines()
        self.transform = transform
        self.base_dir=base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):

        slice_name = self.sample_list[idx].strip('\n')
        img_path = os.path.join(self.base_dir, 'input_'+slice_name+'.npy')
        slope_path = os.path.join(self.base_dir, 'slope_'+slice_name+'.npy')
        image = np.load(img_path)
        image = Image.fromarray(image)
        slope = (np.load(slope_path)[:,:,0]*255).astype(np.uint8)
        slope = Image.fromarray(slope)

        image, slope1,slope = self.transform(image, slope,slope)
        slope = slope-0.5

        return torch.cat([image,slope],dim=0) ,slice_name

    @classmethod
    def decode_target(cls, mask):
        """decode semantic mask to RGB image"""
        return cls.cmap[mask]