from tqdm import tqdm
import network
import utils
import os
import argparse
import numpy as np
from sklearn.metrics import average_precision_score
from torch.utils import data
from datasets.lsdataset import Synapse_dataset
from utils import ext_transforms as et
from metrics import StreamSegMetrics
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn

from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
import time
import wandb

def get_argparser():
    parser = argparse.ArgumentParser()
    #設定最後的分割類別，在本項目中一共兩類(山崩與背景類)
    parser.add_argument("--num_classes", type=int, default=2,
                        help="num classes (default: None)")
    # Deeplab Options
    available_models = sorted(name for name in network.modeling.__dict__ if name.islower() and \
                              not (name.startswith("__") or name.startswith('_')) and callable(
                              network.modeling.__dict__[name])
                              )
    # deeplabv3++模型
    parser.add_argument("--model", type=str, default='deeplabv3plus_mobilenet',   #deeplabv3plus_resnet101 maybe better
                        choices=available_models, help='model name')
    parser.add_argument("--separable_conv", action='store_true', default=False,
                        help="apply separable conv to decoder and aspp")
    parser.add_argument("--output_stride", type=int, default=8, choices=[8, 16])
    "/nas-data/DATA_XIE/test/data/SPOT/train.txt"
    # Train Options
    #填寫訓練集的路径
    parser.add_argument("--dataset", type=str, default='../nas/data/Aerial Photos/frd')          # xie, modified argument 
    #保存的模型wise
    parser.add_argument("--houzhui", type=str, default='GPX')

    parser.add_argument("--test_only", action='store_true', default=False)
    parser.add_argument("--save_val_results", action='store_true', default=True,
                        help="save segmentation results to \"../nas/results\"")
    parser.add_argument("--total_itrs", type=int, default=20e3,
                        help="epoch number (default: 30k)")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="learning rate (default: 0.01)")
    parser.add_argument("--lr_policy", type=str, default='poly', choices=['poly', 'step'],
                        help="learning rate scheduler policy")
    parser.add_argument("--step_size", type=int, default=20000)
    parser.add_argument("--crop_val", action='store_true', default=False,
                        help='crop validation (default: False)')
    parser.add_argument("--batch_size", type=int, default=16,
                        help='batch size (default: 16)')
    parser.add_argument("--val_batch_size", type=int, default=4,
                        help='batch size for validation (default: 4)')
    parser.add_argument("--crop_size", type=int, default=224)

    parser.add_argument("--ckpt", default=None, type=str,
                        help="restore from checkpoint")
    parser.add_argument("--continue_training", action='store_true', default=False)

    parser.add_argument("--loss_type", type=str, default='cross_entropy',
                        choices=['cross_entropy', 'focal_loss'], help="loss type (default: False)")
    parser.add_argument("--gpu_id", type=str, default='0',
                        help="GPU ID")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help='weight decay (default: 1e-4)')
    parser.add_argument("--random_seed", type=int, default=1,
                        help="random seed (default: 1)")
    parser.add_argument("--print_interval", type=int, default=10,
                        help="print interval of loss (default: 10)")
    parser.add_argument("--val_interval", type=int, default=604,
                        help="epoch interval for eval (default: 100)")
    return parser


def get_dataset(opts):
    """ Dataset And Augmentation
    """
    train_transform = et.ExtCompose([
        # et.ExtResize( 512 ),
        et.ExtRandomCrop(size=(opts.crop_size, opts.crop_size)),
        et.ExtColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
        et.ExtRandomHorizontalFlip(),
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
    ])

    val_transform = et.ExtCompose([
        # et.ExtResize( 512 ),
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
    ])
    #這裡填寫重構的訓練及目錄
    train_dst = Synapse_dataset(base_dir=opts.dataset,split='train', transform=train_transform)
    val_dst = Synapse_dataset(base_dir=opts.dataset,split='test', transform=val_transform)          # xie, training test/validate
    return train_dst, val_dst


def validate(opts, model, loader, device):
    """Do validation and return specified samples"""
    NUM_CATEGORIES = 2
    tp = np.zeros(NUM_CATEGORIES)
    fp = np.zeros(NUM_CATEGORIES)
    fn = np.zeros(NUM_CATEGORIES)
    tn = np.zeros(NUM_CATEGORIES)
    ret_samples = []
    iou = np.zeros(NUM_CATEGORIES)    # 增加一個用於儲存每個類別 IOU 的陣列
    if opts.save_val_results:
        if not os.path.exists('../nas/results'):
            os.mkdir('../nas/results')
        denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
        img_id = 0

    with torch.no_grad():
        for i, (images, labels) in tqdm(enumerate(loader)):


            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            outputs = model(images)
            preds = outputs.max(dim=1)[1].cpu().numpy()
            targets = labels.cpu().numpy()

            for cat in range(NUM_CATEGORIES):

                tp[cat] += ((preds == cat) & (targets == cat) & (targets < NUM_CATEGORIES)).sum()
                fp[cat] += ((preds == cat) & (targets != cat) & (targets < NUM_CATEGORIES)).sum()
                fn[cat] += ((preds != cat) & (targets == cat) & (targets < NUM_CATEGORIES)).sum()
                tn[cat] += ((preds != cat) & (targets != cat) & (targets < NUM_CATEGORIES)).sum()
           #訓練的過程中計算指標並保存圖像
            if i<5:
                if opts.save_val_results:
                    for i in range(len(images)):
                        image = images[i,:3].detach().cpu().numpy()
                        target = targets[i]
                        pred = preds[i]

                        image = (denorm(image) * 255).transpose(1, 2, 0).astype(np.uint8)
                        target = (target*255).astype(np.uint8)
                        pred = (pred*255).astype(np.uint8)

                        Image.fromarray(image).save('../nas/results/%d_image.png' % img_id)
                        Image.fromarray(target).save('../nas/results/%d_target.png' % img_id)
                        Image.fromarray(pred).save('../nas/results/%d_pred.png' % img_id)

                        plt.figure()
                        plt.imshow(image)
                        plt.axis('off')
                        plt.imshow(pred, alpha=0.7)
                        ax = plt.gca()
                        ax.xaxis.set_major_locator(matplotlib.ticker.NullLocator())
                        ax.yaxis.set_major_locator(matplotlib.ticker.NullLocator())
                        plt.savefig('../nas/results/%d_overlay.png' % img_id, bbox_inches='tight', pad_inches=0)
                        plt.close()
                        img_id += 1
        for cat in range(NUM_CATEGORIES):
            iou[cat] = tp[cat] / (tp[cat] + fp[cat] + fn[cat])
        print('IOU for each category:', iou)
        iou = np.divide(tp, tp + fp + fn)
        targets_flat = targets.flatten()
        preds_flat = preds.flatten()
        ap = average_precision_score(targets_flat, preds_flat, average=None)
        print('Average precision of each category:', ap)
        print('Mean average precision:', np.mean(ap))
        cm = confusion_matrix(targets_flat, preds_flat)
        print('Confusion matrix:')
        print(cm)

        pre = np.divide(tp, (tp + fp))
        recall = np.divide(tp, (tp + fn))
        f1 = np.divide(2 * pre * recall, (pre + recall))
    return (iou.mean(),f1.mean(),recall.mean(),pre.mean()), ret_samples


def main():
    opts = get_argparser().parse_args()
    opts.num_classes = 2

    # 初始化專案和設定（project 名稱可自訂）
    wandb.init(project="Aerial Photos", config={
        "batch_size": opts.batch_size,
        "learning_rate": opts.lr,
        "epochs": opts.total_itrs,  # 或你用的 epoch 數
        "model": opts.model,
        # 你想記錄的其他超參數
    })


    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device: %s" % device)


    train_dst, val_dst = get_dataset(opts)
    train_loader = data.DataLoader(
        train_dst, batch_size=opts.batch_size, shuffle=True, num_workers=2,
        drop_last=True)  # drop_last=True to ignore single-image batches.
    print(f"[Train] batch:{opts.batch_size}")
    val_loader = data.DataLoader(
        val_dst, batch_size=opts.val_batch_size, shuffle=True, num_workers=2)
    print(f"[Validate] batch:{opts.val_batch_size}")
    print("Train set: %d, Val set: %d" %(len(train_dst), len(val_dst)))

    # Set up model (all models are 'constructed at network.modeling)
    model = network.modeling.__dict__[opts.model](num_classes=opts.num_classes, output_stride=opts.output_stride).cuda()
    if opts.separable_conv and 'plus' in opts.model:
        network.convert_to_separable_conv(model.classifier)
    utils.set_bn_momentum(model.backbone, momentum=0.01)


    # Set up metrics
    metrics = StreamSegMetrics(opts.num_classes)

    # Set up optimizer
    optimizer = torch.optim.SGD(params=[
        {'params': model.backbone.parameters(), 'lr': opts.lr},
        {'params': model.classifier.parameters(), 'lr': opts.lr},
    ], lr=opts.lr, momentum=0.9, weight_decay=opts.weight_decay)

    if opts.lr_policy == 'poly':
        scheduler = utils.PolyLR(optimizer, opts.total_itrs, power=0.9)
    elif opts.lr_policy == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=opts.step_size, gamma=0.1)
    if opts.loss_type == 'focal_loss':
        criterion = utils.FocalLoss(ignore_index=255, size_average=True)
    elif opts.loss_type == 'cross_entropy':
        criterion = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')

    def save_ckpt(path):
        """ save current model
        """
        torch.save({
            "cur_itrs": cur_itrs,
            "model_state": model.module.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": best_score,
        }, path)
        print("Model saved as %s" % path)

    # utils.mkdir('checkpoints')
    # Restore
    best_score = 0.0
    cur_itrs = 0
    cur_epochs = 0
    if opts.ckpt is not None and os.path.isfile(opts.ckpt):
        # https://github.com/VainF/DeepLabV3Plus-Pytorch/issues/8#issuecomment-605601402, @PytaichukBohdan
        checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model)
        model.to(device)
        if opts.continue_training:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            cur_itrs = checkpoint["cur_itrs"]
            best_score = checkpoint['best_score']
            print("Training state restored from %s" % opts.ckpt)
        print("Model restored from %s" % opts.ckpt)
        del checkpoint  # free memory
    else:
        print("[!] Retrain")
        model = nn.DataParallel(model)
        model.to(device)

    # ==========   Train Loop   ==========#
    denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # denormalization for ori images

    if opts.test_only:
        model.eval()
        val_score, ret_samples = validate(
            opts=opts, model=model, loader=val_loader, device=device, metrics=metrics)
        print(metrics.to_str(val_score))
        return

    interval_loss = 0
    while True:  # cur_itrs < opts.total_itrs:
        # =====  Train  =====
        model.train()
        cur_epochs += 1
        for (images, labels) in train_loader:
            cur_itrs += 1

            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            np_loss = loss.detach().cpu().numpy()
            interval_loss += np_loss

            if (cur_itrs) % 10 == 0:
                interval_loss = interval_loss / 10
                print("Epoch %d, Itrs %d/%d, Loss=%f" %
                      (cur_epochs, cur_itrs, opts.total_itrs, interval_loss))
                wandb.log({"train_loss": interval_loss, "iteration": cur_itrs, "epoch": cur_epochs})
                interval_loss = 0.0

            if (cur_itrs) % opts.val_interval == 0:
                save_ckpt('../nas/checkpoints/frd/HL_3_7_latest_%s_os%d_%s.pth' %
                          (opts.model,  opts.output_stride,opts.houzhui))
                print("validation...")
                model.eval()
                val_score, ret_samples = validate(
                    opts=opts, model=model, loader=val_loader, device=device)
                print(val_score)
                wandb.log({"val_score": val_score[0], "iteration": cur_itrs, "epoch": cur_epochs})
                if val_score[0] > best_score:  # save best model
                    best_score = val_score[0]
                    save_ckpt('../nas/checkpoints/frd/HL_3_7_best_%s_os%d_%s.pth' %
                              (opts.model, opts.output_stride,opts.houzhui))

                model.train()
            scheduler.step()

            if cur_itrs >= opts.total_itrs:
                return


if __name__ == '__main__':
  
  total_time = 0

#   for _ in range(10):
  start_time = time.time()  # 記錄開始時間
  main()
  end_time = time.time()  # 記錄結束時間
  total_time += end_time - start_time  # 累加每次的執行時間

#   average_time = total_time / 10  # 計算平均執行時間
  print(f"Average execution time: {total_time:.2f} seconds")
#   print(f"Average execution time: {average_time:.2f} seconds")

# main()
