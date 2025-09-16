from torch.utils.data import dataset
from tqdm import tqdm
import network
import utils
import os
import random
import argparse
import numpy as np
from metrics import StreamSegMetrics
from torch.utils import data
from datasets.lsdataset import Synapse_dataset_test1
from torchvision import transforms as T
from metrics import StreamSegMetrics
from utils import ext_transforms as et
import torch
import torch.nn as nn

from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from glob import glob
import math
import tifffile

Image.MAX_IMAGE_PIXELS = None
import time  # 引入 time 模組
def get_argparser():
    parser = argparse.ArgumentParser()


    # Deeplab Options
    available_models = sorted(name for name in network.modeling.__dict__ if name.islower() and \
                              not (name.startswith("__") or name.startswith('_')) and callable(
                              network.modeling.__dict__[name])
                              )

    parser.add_argument("--model", type=str, default='deeplabv3plus_mobilenet',
                        choices=available_models, help='model name')
    parser.add_argument("--separable_conv", action='store_true', default=False,
                        help="apply separable conv to decoder and aspp")
    parser.add_argument("--output_stride", type=int, default=8, choices=[8, 16])

    # Train Options
    parser.add_argument("--save_val_results_to", default='full_test',
                        help="save segmentation results to the specified dir")

    parser.add_argument("--crop_val", action='store_true', default=False,
                        help='crop validation (default: False)')
    parser.add_argument("--val_batch_size", type=int, default=4,
                        help='batch size for validation (default: 4)')
    parser.add_argument("--crop_size", type=int, default=224)
    parser.add_argument("--overlap", type=int, default=112)
    parser.add_argument("--decide_num", type=int, default=1)    # overlap    //weaktr 3 //deeplab 1 //mctformer 2 
    parser.add_argument("--use-overlay", action='store_true', default=True)
    parser.add_argument("--no-use-overlay", dest='use_overlay', action='store_false')

    #載入的模型路徑
    parser.add_argument("--ckpt", default='../nas/checkpoints/frd/HL_3_7_best_deeplabv3plus_mobilenet_os8_GPX.pth', type=str,
                        help="resume from checkpoint")
    # 載入的測試集路径
    parser.add_argument("--dataset", type=str, default='../nas/data/Aerial Photos/frd')

    # 保存的結果路徑
    parser.add_argument("--result_path", type=str, default='../nas/FULL_test/Aerial Photos/frd/3_7')
    parser.add_argument("--gpu_id", type=str, default='0',
                        help="GPU ID")
    return parser


def crop_and_pad(img, crop_size, overlap_size):
    h, w = img.shape[-2:]  # 假设img是 (C, H, W) 或 (N, C, H, W) 的PyTorch张量
    strides = crop_size - overlap_size
    
    # Calculate the number of crops in each dimension
    num_crops_h = math.ceil((h - crop_size) / strides) + 1
    num_crops_w = math.ceil((w - crop_size) / strides) + 1
    
    # Calculate the required padding for both dimensions
    pad_h = max(0, (num_crops_h - 1) * strides + crop_size - h)
    pad_w = max(0, (num_crops_w - 1) * strides + crop_size - w)
    
    # Pad the image using PyTorch's pad function, which requires a different format
    # Padding order in PyTorch is (left, right, top, bottom)
    img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h), mode='constant', value=0)

    # Generate crops
    for i in range(0, h + pad_h, strides):
        for j in range(0, w + pad_w, strides):
            yield img[:, :, i:i+crop_size, j:j+crop_size], i, j


def main():
    opts = get_argparser().parse_args()
    os.makedirs(opts.result_path, exist_ok=True)
    opts.num_classes = 2


    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device: %s" % device)

    print("decide_num: ", opts.decide_num) # overlap
    # Set up model (all models are 'constructed at network.modeling)
    model = network.modeling.__dict__[opts.model](num_classes=opts.num_classes, output_stride=opts.output_stride)
    if opts.separable_conv and 'plus' in opts.model:
        network.convert_to_separable_conv(model.classifier)
    utils.set_bn_momentum(model.backbone, momentum=0.01)
    
    if opts.ckpt is not None and os.path.isfile(opts.ckpt):
        # https://github.com/VainF/DeepLabV3Plus-Pytorch/issues/8#issuecomment-605601402, @PytaichukBohdan
        checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model)
        model.to(device)
        print("Resume model from %s" % opts.ckpt)
        del checkpoint
    else:
        print("[!] Retrain")
        model = nn.DataParallel(model)
        model.to(device)

    #denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # denormalization for ori images

    val_transform = et.ExtCompose([
        # et.ExtResize( 512 ),
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
    ])

    denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])

    if opts.save_val_results_to is not None:
        os.makedirs(opts.save_val_results_to, exist_ok=True)
    val_dst = Synapse_dataset_test1(base_dir=opts.dataset, split='test', transform=val_transform)
    val_loader = data.DataLoader(val_dst, batch_size=1, shuffle=False, num_workers=0)
    model = model.eval()

    img_id=0

    for input , slice_name in val_loader:
        with torch.no_grad():
            batch_size, _, H, W = input.shape
            if opts.use_overlay:
                output = torch.zeros(batch_size, H, W)
                total_crops = (H // (opts.crop_size - opts.overlap)) * (W // (opts.crop_size - opts.overlap))
                pbar = tqdm(total=total_crops, desc="Processing", unit="crop")
                original_img = input.clone()
                for cropped_img, i, j in crop_and_pad(input, opts.crop_size, opts.overlap):
                    pbar.update(1)
                    if cropped_img.shape[-2:] != (opts.crop_size, opts.crop_size):
                        continue
                    cropped_img = cropped_img.to(device)
                    if i + opts.crop_size > H:
                        h_max = H
                        over_h = i + opts.crop_size - H
                    else:
                        h_max = i + opts.crop_size
                        over_h = 0
                    if j + opts.crop_size > W:
                        w_max = W
                        over_w = j + opts.crop_size - W
                    else:
                        w_max = j + opts.crop_size
                        over_w = 0
                    if over_h > 0 or over_w > 0:
                        result = model(cropped_img).cpu()[:, :, :opts.crop_size - over_h, :opts.crop_size - over_w]
                        result = result.max(dim=1)[1]
                        # result = (result < 0).int()
                    else:
                        result = model(cropped_img).cpu()
                        result = result.max(dim=1)[1]
                        # result = (result < 0).int()

                    output[:, i:h_max, j:w_max] += result
                pbar.close()
                preds = output.cpu().numpy()
                image = original_img[0, :3].detach().cpu().numpy()
                image = (denorm(image) * 255).transpose(1, 2, 0).astype(np.uint8)
                pred = preds[0]
                pred = pred.astype(np.uint8)
                blind_area = np.zeros((H, W), dtype=np.uint8)
                blind_area[0:opts.crop_size, :] = 1 # top
                blind_area[:, 0:opts.crop_size] = 1 # left
                blind_area[H - opts.crop_size:H, :] = 1 # bottom
                blind_area[:, W - opts.crop_size:W] = 1 # right
                pred[(blind_area == 1) & (pred >= 1)] = opts.decide_num
                pred[pred >= opts.decide_num] = 255
                pred[pred < opts.decide_num] = 0
            else:
                output = torch.zeros(batch_size, 2, H, W)
                for h in tqdm(range((input.size(2) // 512) + 1)):
                    for w in range((input.size(3) // 512) + 1):
                        if h * 512 + 512 > input.size(2):
                            hmin = input.size(2) - 512
                            hmax = input.size(2)
                        else:
                            hmin = h * 512
                            hmax = h *512 + 512

                        if w * 512 + 512> input.size(3):
                            wmin = input.size(3) - 512
                            wmax = input.size(3)
                        else:
                            wmin = w * 512
                            wmax = w * 512 + 512

                        inputs = input[:, :, hmin:hmax, wmin:wmax].to(device)

                        output[:, :, hmin:hmax, wmin:wmax] = model(inputs).cpu()
                print(f"output shape: {output.shape}")
                print(f"output max: {output.max(dim=1)[1].shape}")
                preds = output.max(dim=1)[1].cpu().numpy()
                image = input[0, :3].detach().cpu().numpy()
                image = (denorm(image) * 255).transpose(1, 2, 0).astype(np.uint8)


                pred = preds[0]
                pred = (pred * 255).astype(np.uint8)

            # tifffile.imwrite(os.path.join(opts.result_path, '%d_image.tif' % img_id), image)
            slice_name_str = str(slice_name).strip("(),").replace("'", "")
            tifffile.imwrite(os.path.join(opts.result_path, slice_name_str + '_pred.tif'), pred)
            img_id += 1

if __name__ == '__main__':
  total_time = 0

# for _ in range(10):
#     start_time = time.time()  # 記錄開始時間
#     main()
#     end_time = time.time()  # 記錄結束時間
#     total_time += end_time - start_time  # 累加每次的執行時間

# average_time = total_time / 10  # 計算平均執行時間
# print(f"Average execution time: {average_time:.2f} seconds")

main()

