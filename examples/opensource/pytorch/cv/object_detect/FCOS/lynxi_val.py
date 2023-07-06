import argparse
import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'fcos'  # fcos root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer
from fcos import Fcos, fcos_config

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, help='model path')
    parser.add_argument('--torchmodel', type=str, default='', help='torch model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--dataset_path', type=str, default='', help='dataset root path')
    parser.add_argument('--output_path', type=str, default='', help='dev result output path')
    args = parser.parse_args()
    return args

def main(opt):
    f = Fcos(config_file=fcos_config('FCOS_imprv_R_50_FPN_1x'), load_checkpoint=opt.torchmodel)     # 先加载torch模型
    if opt.model is not None:
        assert 'Net_0' in opt.model, print('invalid lyngor model path!')
        f.model = lynxiInfer(opt.model)
        f.evaluate(
            dataset_dir=opt.dataset_path, 
            output_directory=opt.output_path,
            use_lynxi=True,
            )
    else:
        f.evaluate(
            dataset_dir=opt.dataset_path, 
            output_directory=opt.output_path,
            )

if __name__ == "__main__":
    opt = parser_args()
    main(opt)
    