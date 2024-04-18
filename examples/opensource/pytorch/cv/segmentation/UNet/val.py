import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'Pytorch-UNet'  # Pytorch-UNet root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

import torch.nn.functional as F
from tqdm import tqdm

from utils.dice_score import multiclass_dice_coeff, dice_coeff

from utils.data_loading import CarvanaDataset
from unet import UNet

from torch.utils.data import DataLoader, random_split

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, torchInfer, pad_to_batch

@torch.no_grad()
def evaluate(net, dataloader, device, use_apu):
    num_val_batches = len(dataloader)
    dice_score = 0

    n_classes = 2

    # iterate over the validation set
    for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
        image, mask_true = batch['image'], batch['mask']

        # print(image.shape, mask_true.shape)
        # move images and labels to correct device and type
        if use_apu:
            image = image.type(torch.uint8)
            image = image.permute(0, 2, 3, 1)
            image = image.numpy()
        else:
            image = image.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            image = image / 255.0
        mask_true = mask_true.to(device=device, dtype=torch.long)

        # predict the mask
        mask_pred = net(image)
        if isinstance(mask_pred, list):
            mask_pred = torch.from_numpy(mask_pred[0])

        if n_classes == 1:
            assert mask_true.min() >= 0 and mask_true.max() <= 1, 'True mask indices should be in [0, 1]'
            mask_pred = (F.sigmoid(mask_pred) > 0.5).float()
            # compute the Dice score
            dice_score += dice_coeff(mask_pred, mask_true, reduce_batch_first=False)
        else:
            assert mask_true.min() >= 0 and mask_true.max() < n_classes, 'True mask indices should be in [0, n_classes['
            # convert to one-hot format
            mask_true = F.one_hot(mask_true, n_classes).permute(0, 3, 1, 2).float()
            mask_pred = F.one_hot(mask_pred.argmax(dim=1), n_classes).permute(0, 3, 1, 2).float()
            # compute the Dice score, ignoring background
            dice_score += multiclass_dice_coeff(mask_pred[:, 1:], mask_true[:, 1:], reduce_batch_first=False)

    return dice_score / max(num_val_batches, 1)

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model.pt path')
    parser.add_argument('--val_img', type=str, default='./dataset/carvana/imgs/', help='val image dir')
    parser.add_argument('--val_mask', type=str, default='./dataset/carvana/masks/', help='val masks dir')
    parser.add_argument('--resize_size', type=int, default=256, help='image resize size')
    parser.add_argument('--scale', type=float, default=0.5, help='unet model scale')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    opt = parse_opt()

    # 1. load dataset
    dataset = CarvanaDataset(opt.val_img, opt.val_mask, opt.scale, opt.resize_size)

    # 2. Split into train / validation partitions
    n_val = int(len(dataset) * 0.1)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(0))

    # 3. load model
    device = torch.device('cpu')
    use_apu = True if 'Net_0' in opt.model else False
    use_pt = True if '.pth' in opt.model else False
    model = None
    batch_size = 1
    if use_apu:
        model = lynxiInfer(opt.model)
        batch_size = model.batch_size
    else:
        if use_pt:
            model = UNet(n_channels=3, n_classes=2, bilinear=False)
            state_dict = torch.load(opt.model, map_location=device)
            mask_values = state_dict.pop('mask_values', [0, 1])
            model.load_state_dict(state_dict)
            model.eval()
        else:
            model = torchInfer(opt.model)

    val_loader = DataLoader(val_set, shuffle=False, drop_last=True, batch_size=batch_size, num_workers=0, pin_memory=True)

    print_name = 'torch' if not use_apu else 'apu'
    print_name = print_name + '_quant' if 'quant' in opt.model else ''
    pred = evaluate(model, val_loader, device, use_apu)
    print('{} dice_coeff: {}'.format(print_name, pred))
