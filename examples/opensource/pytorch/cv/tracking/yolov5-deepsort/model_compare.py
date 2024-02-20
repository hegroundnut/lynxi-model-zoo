from pathlib import Path
import argparse
import numpy as np

import torch
from torch.nn.functional import mse_loss

from tqdm import tqdm

import sys, os
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT / 'Yolov5_StrongSORT_OSNet') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet'))  # add ROOT to PATH
if str(ROOT / 'Yolov5_StrongSORT_OSNet/yolov5') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/yolov5'))  # add yolov5 ROOT to PATH
if str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort'))  # add strong_sort ROOT to PATH
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort/deep/reid'))  # add strong_sort/deep/reid ROOT to PATH
if str(ROOT.parents[5] / 'python') not in sys.path:
    sys.path.append(str(ROOT.parents[5] / 'python'))
ROOT = Path(os.path.relpath(ROOT / 'Yolov5_StrongSORT_OSNet', Path.cwd()))  # relative

from strong_sort.deep.reid_model_factory import show_downloadeable_models, get_model_url, get_model_name
from strong_sort.deep.reid.torchreid.utils import check_isfile, load_pretrained_weights, compute_model_complexity
from strong_sort.deep.reid.torchreid.models import build_model as deep_sort_build_model

from excuter import lynxiInfer

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--torchmodel', type=str, default='', help='torch model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[256, 128], help='input image size')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

def load_model(weight):
    model_name = get_model_name(Path(weight))
    model = deep_sort_build_model(
        model_name,
        num_classes=1,
        pretrained=False,
        use_gpu=False,
    )

    load_pretrained_weights(model, weight)

    return model

@torch.no_grad()
def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[256, 128], batch_size=1):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (batch_size, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)
        input_framework = (input_framework - mean) / variance
        input_framework = input_framework.transpose(0, 3, 1, 2)
        input_framework = input_framework.astype(np.float32)

        lynxi_out = lynxi_model(input)
        framework_out = framework_model(torch.from_numpy(input_framework))

        mse_dif += mse_loss(torch.from_numpy(lynxi_out[0]), framework_out).item()
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    lynxi_model = lynxiInfer(args.model, args.device)

    batch_size = lynxi_model.batch_size
    print('[Info]: use batch size {}'.format(batch_size))

    pt_model = load_model(args.torchmodel)
    pt_model.eval()

    mse_diff = model_compare(lynxi_model, pt_model, num_loop=100, mean=args.mean, variance=args.variance, imgsz=args.imgsz, batch_size=batch_size)
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))