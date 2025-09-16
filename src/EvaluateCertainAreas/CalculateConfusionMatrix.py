import numpy as np
from PIL import Image

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

import PIL
from sklearn.metrics import confusion_matrix

pictures = [2500]  #
for i in range(len(pictures)):
    
    I1 = Image.open('./TDO/gt'+str(pictures[i])+'.png') 
    I2 = Image.open('./TDO/pre'+str(pictures[i])+'.png') 


    image1 = np.array(I1)
    image2 = np.array(I2)
    pixels_image1 = image1.ravel()
    pixels_image2 = image2.ravel()

    # 計算混淆矩陣
    TN, FP, FN, TP = confusion_matrix(pixels_image1, pixels_image2).ravel()

    accuracy = (TP + TN) / (TP + FP + FN + TN)
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f1_score = 2 * (precision * recall) / (precision + recall)

    print(int(pictures[i]), "M^2 = ")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-Score:", f1_score)

    print("Confusion Matrix:")


    print("TN:",TN, "FP:",FP,"FN:", FN,"TP:", TP)
    print("---------------------------------")


