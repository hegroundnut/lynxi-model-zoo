from pathlib import Path
import argparse
import numpy as np

import torch
from torch.nn.functional import mse_loss

from tqdm import tqdm
import lyngor

import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, torchInfer

ROOT = FILE.parents[0] / 'ssd.pytorch'  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH

from data import VOC_CLASSES 
from layers import *
from ssd import build_ssd

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--torchmodel', type=str, default='', help='torch model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):

    num_feas = len(lynxi_out)
    mse_diff = 0.0

    for i in range(num_feas):
        mse_diff += mse_loss(torch.from_numpy(lynxi_out[i]), framework_out[i].detach()).item()

    return mse_diff / num_feas

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        # lyngor模型输入，支持精度int8，输入形状 NHWC
        input_ = np.random.randint( 0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        lynxi_out = lynxi_model(input_)

        # torch模型输入，支持精度float32，输入形状 NCHW
        input_ = input_.astype(np.float32)
        input_ -= mean
        input_ = input_.transpose(0, 3, 1, 2)

        framework_out = framework_model(torch.from_numpy(input_))

        # [loc, class, priors]
        mse_dif += compute_mse(lynxi_out[:2], framework_out[:2])
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    # 加载lyngor、torch模型
    lynxi_model = lynxiInfer(args.model, args.device)

    num_classes = len(VOC_CLASSES) + 1
    assert num_classes == 21
    pt_model = build_ssd('train', 300, num_classes)    # initialize SSD
    pt_model.load_weights(args.torchmodel)
    pt_model.eval()

    # 固定尺寸输入
    imgsz = [300, 300]

    mse_diff = model_compare(
        lynxi_model, 
        pt_model, 
        num_loop=1000, 
        mean=args.mean, 
        variance=args.variance,
        imgsz=imgsz,
        )
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))