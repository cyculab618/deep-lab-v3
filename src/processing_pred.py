import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import os
from tqdm import tqdm
from natsort import natsorted
import random
import tifffile as tf
import matplotlib.pyplot as plt



def makedirs(dirs: str):
    """
    Create tree of directories

    Parameters:
        dirs: directory tree to be created

    Returns:
        None
    """
    if not os.path.exists(dirs):
        os.makedirs(dirs)

    return


if __name__ == '__main__':

    part = 'areal'

    # path to image data
    data_path = f'./new datasets/{part}/image'
    slope_path = f'./new datasets/{part}/slope'
    label_path = f'./new datasets/{part}/label'

    # create directories to save preprocessed images and masks
    makedirs(f'./data/{part}/imgs')
    makedirs(f'./data/{part}/slope')

    # init list to collect metadata
    meta_data = []

    # get sorted list of the images from input data path
    files = os.listdir(data_path)
    files = natsorted(files)

    # iterate over images and split them on tiles
    tests=[]
    for k,file in tqdm(enumerate(files)):
        # load original image and mask
        try:
            img = tf.imread(f'{data_path}/{file}')
            # img = np.array(img)
            # img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            img = cv2.resize(img,(int(img.shape[1]), int(img.shape[0])), interpolation=cv2.INTER_NEAREST)
            file3 = file.replace('_c8', '_slp')
            slope = tf.imread(f'{slope_path}/{file3}')
            slope = np.array(slope)
            slope = cv2.resize(slope, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            file4 = file.replace('_c8', '_ls')
            label = tf.imread(f'{label_path}/{file4}')
            # print("here")
            label_np = np.array(label)/ 255.0  #label數據normalization（一共兩類，0,1）
        except:
            print('cuowu')
        else:
            slope = slope / np.max(slope)
            slope = slope[:, :, np.newaxis]
            tests.append(file.split('.')[0])
            img=img
            slope = slope


            np.save(f'./data/{part}/input_%s.npy'%file.split('.')[0], img)
            np.save(f'./data/{part}/slope_%s.npy'%file.split('.')[0], slope)
            np.save(f'./data/{part}/label_%s.npy'%file.split('.')[0], label_np)
        # plt.figure()
        # plt.subplot(1,2,1)
        # plt.imshow(img)
        # plt.subplot(1, 2, 2)
        # plt.imshow(slope)
        # plt.show()

    test_file = open(f'./data/{part}/test.txt', 'w') 
    val_file = open(f'./data/{part}/valid.txt', 'w') 
    for k in tests:
        test_file.write(k+'\n')
    test_file.close()

    for i in tests:
        val_file.write(i+'\n')
    val_file.close()

