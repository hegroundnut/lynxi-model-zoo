from pathlib import Path
import argparse
import numpy as np

import torch
from torch.nn.functional import mse_loss

from tqdm import tqdm

import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, torchInfer
from Face_Pytorch.backbone.cbam import * 

ROOT = FILE.parents[0] / 'Face_Pytorch'  # Face_Pytorch root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH


def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--weight', type=str, default='', help='torch model')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[112,112], help='input image size, h, w')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--num_loop', type=int, default=100, help='num loop for infer')
    args = parser.parse_args()
    return args

def merge_out(out):
    outputs = [torch.from_numpy(x) for x in out]
    outputs = torch.cat([x.reshape(x.shape[0], -1, x.shape[-1]).contiguous() for x in outputs], 1)
    return outputs

def compute_mse(lynxi_out, framework_out):
    num_feas = len(lynxi_out)
    mse_diff = 0.0

    for i in range(num_feas):
        mse_diff += mse_loss(torch.from_numpy(lynxi_out[i]), framework_out[i]).item()

    return mse_diff / num_feas

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[112, 112]):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        input = np.random.randn(1, 3, imgsz[0], imgsz[1])
        input_framework = input.astype(np.float32)
        framework_out = framework_model(torch.from_numpy(input_framework))

        lyn_input = input.transpose(0,2,3,1).astype(np.float16)
        lyn_input /= variance
        lynxi_out = lynxi_model(lyn_input)[0]

        mse_dif += compute_mse(lynxi_out, framework_out)
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    lynxi_model = lynxiInfer(args.model, args.device)   
    net = torch.load(args.weight, map_location="cpu")
    net.eval()

    mse_diff = model_compare(
        lynxi_model, 
        net, 
        num_loop=args.num_loop, 
        mean=args.mean, 
        variance=args.variance,
        imgsz=args.imgsz
        )
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))