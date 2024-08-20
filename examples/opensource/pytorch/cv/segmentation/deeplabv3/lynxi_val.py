import argparse
import json
import os
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'pytorch-deeplab-xception/'  # pytorch-deeplab-xception root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from lynxi_model_build import load_model
from utils.metrics import Evaluator
from dataloaders.datasets import pascal
from torch.utils.data import DataLoader

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, pad_to_batch

import torch.nn.functional as F

def validation(
        data,
        weights=None,  # model.pt path(s)
        batch_size=32,  # batch size
        imgsz=513,  # inference size (pixels)
        mean=[0.0],
        std=[1.0]
):
    batch_size = 1
    # Initialize/load model and set device
    use_lynxi = False
    model = None
    if 'Net_0' in weights[0]:
        use_lynxi = True
        model = lynxiInfer(weights[0], cover_type=False)
        batch_size = model.batch_size
    elif '.pth' in weights[0]:
        use_lynxi = False
        model = load_model(weights[0])

    val_set = pascal.VOCSegmentation(opt, base_dir=data, split='val')
    num_class = val_set.NUM_CLASSES

    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    evaluator = Evaluator(num_class)
    evaluator.reset()

    tbar = tqdm(val_loader, desc='\r')
    for i, sample in enumerate(tbar):
        image, target = sample['image'], sample['label']
        with torch.no_grad():
            if use_lynxi:
                image = image.permute(0, 2, 3, 1) # nchw -> nhwc
                image *= torch.Tensor(std)
                image += torch.Tensor(mean)
                image *= 255.0
                image = image.detach().numpy().astype(np.uint8)
                batch_in, valid_batch = pad_to_batch(image, batch_size)
                output = model(batch_in)[0]
                pred = output[:valid_batch]
            else:
                output = model(image)
                pred = output.data.cpu().numpy()
            
        target = target.cpu().numpy()
        pred = np.argmax(pred, axis=1)
        evaluator.add_batch(target, pred)

    # Fast test during the training
    Acc = evaluator.Pixel_Accuracy()
    Acc_class = evaluator.Pixel_Accuracy_Class()
    mIoU = evaluator.Mean_Intersection_over_Union()
    FWIoU = evaluator.Frequency_Weighted_Intersection_over_Union()

    print('Validation:')

    print("Acc:{}, Acc_class:{}, mIoU:{}, fwIoU: {}".format(Acc, Acc_class, mIoU, FWIoU))


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=ROOT / 'data/coco128-seg.yaml', help='dataset.yaml path')
    parser.add_argument('--weights', nargs='+', type=str, default=ROOT / 'yolov5s-seg.pt', help='model path(s)')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--mean', nargs='+', type=float, default=(0.485, 0.456, 0.406), help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=(0.229, 0.224, 0.225), help='norm variance')
    parser.add_argument('--imgsz', type=int, default=513, help='inference size (pixels)')
    parser.add_argument('--base_size', type=int, default=513, help='inference size (pixels)')
    parser.add_argument('--crop_size', type=int, default=513, help='inference size (pixels)')
    parser.add_argument('--device', default='cpu', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    opt = parser.parse_args()

    return opt


if __name__ == "__main__":
    opt = parse_opt()
    validation(opt.data,
               opt.weights,
               opt.batch_size,
               opt.imgsz,
               opt.mean,
               opt.variance)
