from pathlib import Path
import argparse
import numpy as np

import torch
from torch.nn.functional import mse_loss

from tqdm import tqdm

import sys, os
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer

ROOT = FILE.parents[0] / 'PyTorch_YOLOv4'  # YOLOv4 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.models import *

def load_model(cfg, imgsz, modelpath):

    device = torch.device('cpu')
    model = Darknet(cfg, imgsz)
    try:
        model.load_state_dict(torch.load(modelpath, map_location=device)['model'])
        #model = attempt_load(weights, map_location=device)  # load FP32 model
        #imgsz = check_img_size(imgsz, s=model.stride.max())  # check img_size
    except:
        load_darknet_weights(model, modelpath)
    model.to(device).eval()

    return model

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--weight', type=str, default='', help='torch model')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640,640], help='input image size, h, w')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

@torch.no_grad()
def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)
        input_framework[:, :, :, 0] = (input_framework[:, :, :, 0] - mean[0]) / variance[0]
        input_framework[:, :, :, 1] = (input_framework[:, :, :, 1] - mean[0]) / variance[0]
        input_framework[:, :, :, 2] = (input_framework[:, :, :, 2] - mean[0]) / variance[0]
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input)
        framework_out = framework_model(torch.from_numpy(input_framework))

        # import pdb; pdb.set_trace()
        mse_dif += mse_loss(torch.from_numpy(lynxi_out[0]), framework_out).item()
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    lynxi_model = lynxiInfer(args.model, args.device)
    
    model_name = Path(args.weight).stem
    cfg = f'./PyTorch_YOLOv4/cfg/{model_name}.cfg' if model_name == 'yolov4' else args.weight.replace('.weights', '.cfg')

    print(cfg)
    framework_model = load_model(cfg, args.imgsz, args.weight)

    framework_model.eval()

    mse_diff = model_compare(lynxi_model, framework_model, num_loop=10, mean=args.mean, variance=args.variance, imgsz=args.imgsz)
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))