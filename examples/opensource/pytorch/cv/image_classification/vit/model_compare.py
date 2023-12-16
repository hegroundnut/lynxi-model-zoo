from pathlib import Path
import argparse
import numpy as np

import torch
from torch.nn.functional import mse_loss
from transformers import ViTForImageClassification

from tqdm import tqdm

import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--weight', type=str, default='', help='torch model')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):
    num = len(lynxi_out)
    mse_diff = 0.0
    for out0, out1 in zip(lynxi_out, framework_out):
        mse_diff += mse_loss(torch.from_numpy(out0), out1).item()

    return mse_diff / num

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0]):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (1, 224, 224, 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)
        input_framework[:, :, :, 0] = (input_framework[:, :, :, 0] - mean[0]) / variance[0]
        input_framework[:, :, :, 1] = (input_framework[:, :, :, 1] - mean[1]) / variance[1]
        input_framework[:, :, :, 2] = (input_framework[:, :, :, 2] - mean[2]) / variance[2]
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input)
        framework_out = framework_model(torch.from_numpy(input_framework))
        mse_dif += compute_mse(lynxi_out, framework_out)
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    if len(args.mean) == 1:
        args.mean = (args.mean[0], args.mean[0], args.mean[0])
    if len(args.variance) == 1:
        args.variance = (args.variance[0], args.variance[0], args.variance[0])

    lynxi_model = lynxiInfer(args.model, args.device)
    # Load model
    framework_model = ViTForImageClassification.from_pretrained(args.weight)
    framework_model.config.return_dict = False
    framework_model.eval()

    mse_diff = model_compare(lynxi_model, framework_model, num_loop=1000, mean=args.mean, variance=args.variance)
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))