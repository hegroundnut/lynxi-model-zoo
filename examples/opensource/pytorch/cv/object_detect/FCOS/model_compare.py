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

ROOT = FILE.parents[0] / 'fcos'  # fcos root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
from fcos import Fcos, fcos_config

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--torchmodel', type=str, default='./weights/FCOS_imprv_R_50_FPN_1x.pth', help='torch model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):
    num_feas = len(lynxi_out)
    mse_diff = 0.0

    for i in range(num_feas):
        mse_diff += mse_loss(torch.from_numpy(lynxi_out[i]), framework_out[i]).item()

    return mse_diff / num_feas

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        input_ = np.random.randint( 0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input_.astype(np.float32)
        input_framework -= mean
        input_framework /= variance
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input_)
        framework_out = framework_model(torch.from_numpy(input_framework))

        mse_dif += compute_mse(lynxi_out, framework_out)
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    lynxi_model = lynxiInfer(args.model, args.device)

    pt_model = Fcos(config_file=fcos_config('FCOS_imprv_R_50_FPN_1x'), load_checkpoint=args.torchmodel).model
    pt_model.eval()
    imgsz = [800, 1200]

    mse_diff = model_compare(
        lynxi_model, 
        pt_model, 
        num_loop=10, 
        mean=args.mean, 
        variance=args.variance,
        imgsz=imgsz,
        )
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))