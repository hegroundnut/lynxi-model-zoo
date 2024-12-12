from pathlib import Path
import argparse

import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer
from lynxi_model_build import repvgg_softmax
from ILSVRC_evalute import run_val

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--weight', type=str, default='', help='caffemodel')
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
        name = str(Path(args.model).stem)
        infer_model = repvgg_softmax(args.model, name)
        infer_model.eval()
        use_normal = True
        return_pt = True
    elif 'Net_0' in args.model:
        infer_model = lynxiInfer(args.model, args.device)
        name = str(Path(args.model).parents[0])
        use_normal = False
        return_pt = False
        batch_size = infer_model.batch_size

    if len(args.mean) == 1:
        args.mean = (args.mean[0], args.mean[0], args.mean[0])
    if len(args.variance) == 1:
        args.variance = (args.variance[0], args.variance[0], args.variance[0])

    val_list = str(Path(args.dataset_root).parents[0] / 'list_val.txt')
    top1, top5 = run_val(infer_model, args.dataset_root, val_txt=val_list, use_normal=use_normal, mean=args.mean, variance=args.variance, swap_rb=True, return_pt=return_pt, batch_size=batch_size)
    print('{}: top1: {}, top5: {}'.format(name, top1, top5))
