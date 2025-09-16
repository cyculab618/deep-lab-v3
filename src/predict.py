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
from datasets.lsdataset import Synapse_dataset_test
from torchvision import transforms as T
from metrics import StreamSegMetrics
from utils import ext_transforms as et
import torch
import torch.nn as nn

from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from glob import glob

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
    parser.add_argument("--crop_size", type=int, default=513) #default=513

    #載入的模型路徑
    parser.add_argument("--ckpt", default='checkpoints/6m_best_deeplabv3plus_mobilenet_os8_GPX.pth', type=str,
                        help="resume from checkpoint")
    #載入的測試集路徑
    parser.add_argument("--dataset", type=str, default='./data/20220311_test')
    #保存的結果路徑
    parser.add_argument("--result_path", type=str, default='./FULL_test/20220311_test')
    parser.add_argument("--gpu_id", type=str, default='1',
                        help="GPU ID")
    return parser

def main():
    opts = get_argparser().parse_args()

    os.makedirs(opts.result_path,exist_ok=True)

    opts.num_classes = 2


    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device: %s" % device)

    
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
    val_dst = Synapse_dataset_test(base_dir=opts.dataset, split='test', transform=val_transform)
    val_loader = data.DataLoader(val_dst, batch_size=1, shuffle=False, num_workers=0)
    model = model.eval()

    img_id=0
    NUM_CATEGORIES = 2
    tp = np.zeros(NUM_CATEGORIES)
    fp = np.zeros(NUM_CATEGORIES)
    fn = np.zeros(NUM_CATEGORIES)
    tn = np.zeros(NUM_CATEGORIES)
    iou = np.zeros(NUM_CATEGORIES)  # 增加一個用於儲存每個類別 IOU 的陣列

    for (input, labels) in val_loader:
        with torch.no_grad():
            output = torch.zeros(input.size(0), 2, input.size(2), input.size(3))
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
            preds = output.detach().max(dim=1)[1].cpu().numpy()
            # preds[mask==0]=0

            image = input[0, :3].detach().cpu().numpy()
            target = labels.cpu().numpy()

            pred = preds[0]

            for cat in range(NUM_CATEGORIES):
                # tp[cat] += ((prediction == cat) & (label == cat) & (label < NUM_CATEGORIES)).sum()
                # fp[cat] += ((prediction == cat) & (label != cat) & (label < NUM_CATEGORIES)).sum()
                # fn[cat] += ((prediction != cat) & (label == cat) & (label < NUM_CATEGORIES)).sum()

                tp[cat] += ((pred == cat) & (target == cat) & (target < NUM_CATEGORIES)).sum()
                fp[cat] += ((pred == cat) & (target != cat) & (target < NUM_CATEGORIES)).sum()
                fn[cat] += ((pred != cat) & (target == cat) & (target < NUM_CATEGORIES)).sum()
                tn[cat] += ((pred != cat) & (target != cat) & (target < NUM_CATEGORIES)).sum()

            image = (denorm(image) * 255).transpose(1, 2, 0).astype(np.uint8)
            target = (target*255).astype(np.uint8)
            pred = (pred*255).astype(np.uint8)

            Image.fromarray(image).save(os.path.join(opts.result_path,'%d_image.tif' % img_id))
            # Image.fromarray(target).save(os.path.join(opts.result_path,'%d_target.tif' % img_id))
            Image.fromarray(pred).save(os.path.join(opts.result_path,'%d_pred.tif' % img_id))
            img_id+=1
            for cat in range(NUM_CATEGORIES):
                iou[cat] = tp[cat] / (tp[cat] + fp[cat] + fn[cat])

            print('IOU for each category:', iou)

            iou = np.divide(tp, tp + fp + fn)

            pre = np.divide(tp, (tp + fp))
            recall = np.divide(tp, (tp + fn))
            f1 = np.divide(2 * pre * recall, (pre + recall))

            print('---------------------------------------------------')
            print('mIOU: ', iou.mean())
            print('Ave.F1', f1.mean())
            print('Ave.recall', recall.mean())
            print('Ave.precision', pre.mean())
            print('---------------------------------------------------')
    





if __name__ == '__main__':
    main()
