from pathlib import Path
import argparse

import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, torchInfer
from ILSVRC_evalute import run_val, run_val_dataloader

import torch
from torchvision.models.shufflenetv2 import *
from lynxi_model_build import model_arch_dict

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--dataset_root', type=str, default='./dataset/ilsvrc2012/ILSVRC2012_val', help='dataset root path')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parser_args()

    infer_model = None
    batch_size = 1
    if '.pt' in args.model or '.pth' in args.model or 'torchscript' in args.model:
        infer_model = torchInfer(args.model)
        name = str(Path(args.model).stem)
        arch = model_arch_dict[name]
        infer_model = eval(arch)()
        infer_model.load_state_dict(torch.load(args.model, map_location=torch.device('cpu')))
        infer_model.eval()
        use_normal = True
    elif 'Net_0' in args.model:
        infer_model = lynxiInfer(args.model, args.device)
        name = str(Path(args.model).parents[0])
        use_normal = False
        batch_size = infer_model.batch_size

    if len(args.mean) == 1:
        args.mean = (args.mean[0], args.mean[0], args.mean[0])
    if len(args.variance) == 1:
        args.variance = (args.variance[0], args.variance[0], args.variance[0])

    # 转换成pytorch的mean和std
    args.mean = [mean if mean < 1. else mean / 255 for mean in args.mean]
    args.variance = [std if std < 1. else std / 255 for std in args.variance]

    val_list = str(Path(args.dataset_root).parents[0] / 'list_val.txt')
    top1, top5 = run_val_dataloader(infer_model, args.dataset_root, val_txt=val_list, use_normal=use_normal, mean=args.mean, variance=args.variance, swap_rb=True, return_pt=use_normal, batch_size=batch_size)
    print('{}: top1: {}, top5: {}'.format(name, top1, top5))
