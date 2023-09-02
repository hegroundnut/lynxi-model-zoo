from pathlib import Path
import argparse
import numpy as np

import torch
# import tensorflow as tf
from torch.nn.functional import mse_loss

from tqdm import tqdm

import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, torchInfer

ROOT = FILE.parents[0] / 'pytorch-cifar100'  # openpose root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH

from models.mobilenet import MobileNet
# from src import util

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--torchmodel', type=str, default='', help='torch model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--mean', nargs='+', type=float, default=[128], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[256.0], help='norm std')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[184, 368], help='image (h, w)')

    args = parser.parse_args()
    return args

def merge_out(out):
    outputs = [torch.from_numpy(x) for x in out]
    outputs = torch.cat([x.reshape(x.shape[0], -1, x.shape[-1]).contiguous() for x in outputs], 1)
    return outputs

def merge_out(lynxi_out):
    outputs = [torch.from_numpy(x) for x in lynxi_out]
    outputs = torch.cat([x.reshape(x.shape[0], -1, x.shape[-1]).contiguous() for x in outputs], 1)
    return outputs

def compute_mse(lynxi_out, framework_out):
    mse_diff = 0
    for i in range(len(lynxi_out)):
        mse_diff += mse_loss(lynxi_out[i], framework_out[i]).item()
    return mse_diff

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[384, 640]):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)
        input_framework -= mean
        input_framework /= variance
        input_framework = input_framework.transpose(0, 3, 1, 2)
        lynxi_out = merge_out(lynxi_model(input))
        framework_out = framework_model(torch.from_numpy(input_framework))
        framework_out = torch.squeeze(framework_out) #resize 
        lynxi_out = np.squeeze(lynxi_out) #resize
        mse_dif += compute_mse(lynxi_out, framework_out)
    
    return mse_dif / num_loop

def model_compare_torch(torchscript_model, framework_model, variance=[1.0], imgsz=[640, 640]):

    input = np.random.randint(0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
    input_framework = input.astype(np.float32)
    input_framework /= variance
    input_framework = input_framework.transpose(0, 3, 1, 2)

    in_ = torch.from_numpy(input_framework)
    torchscript_out = torchscript_model(in_)
    framework_out, _ = framework_model(in_)
    mse_dif = mse_loss(torchscript_out, framework_out)
    
    return mse_dif

if __name__ == "__main__":

    args = parser_args()
    

    lynxi_model = lynxiInfer(args.model, args.device)

    WEIGHTPTH = FILE.parents[0] / 'weights/mobilenet.pth'
    pt_model = MobileNet()
    pt_model.load_state_dict(torch.load(WEIGHTPTH, map_location=torch.device('cpu')))
    pt_model.eval()

    #manipulate mean and variance
    new_mean = np.array(args.mean)*255
    new_variance = np.array(args.variance)*255

    mse_diff = model_compare(lynxi_model, pt_model, num_loop=100, mean=new_mean, variance=new_variance, imgsz=args.imgsz)

    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))