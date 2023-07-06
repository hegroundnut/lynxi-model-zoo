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

ROOT = FILE.parents[0] / 'Pytorch_Retinaface'  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH

from models.retinaface import RetinaFace
from data import cfg_mnet, cfg_re50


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
        mse_diff += mse_loss(torch.from_numpy(lynxi_out[i]), framework_out[i]).item()

    return mse_diff / num_feas

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        # lyngor模型输入，支持精度float16，输入形状 NHWC
        input_ = np.random.randint( 0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)

        # torch模型输入，支持精度float32，输入形状 NCHW
        input_framework = input_.astype(np.float32)
        input_framework -= mean
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input_)
        framework_out = framework_model(torch.from_numpy(input_framework))

        mse_dif += compute_mse(lynxi_out, framework_out)
    
    return mse_dif / num_loop


def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    print('Missing keys:{}'.format(len(missing_keys)))
    print('Unused checkpoint keys:{}'.format(len(unused_pretrained_keys)))
    print('Used keys:{}'.format(len(used_pretrained_keys)))
    assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'
    return True


def remove_prefix(state_dict, prefix):
    ''' Old style model is stored with all names of parameters sharing common prefix 'module.' '''
    print('remove prefix \'{}\''.format(prefix))
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}

def load_model(model, pretrained_path, load_to_cpu):
    print('Loading pretrained model from {}'.format(pretrained_path))
    if load_to_cpu:
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage)
    else:
        device = torch.cuda.current_device()
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage.cuda(device))
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model

if __name__ == "__main__":
    args = parser_args()

    # 加载lyngor、torch模型
    lynxi_model = lynxiInfer(args.model, args.device)

    pt_model = RetinaFace(cfg=cfg_re50, phase = 'test')
    pt_model = load_model(pt_model, args.torchmodel, True)
    pt_model.eval()

    # 固定尺寸输入
    imgsz = [800, 1200]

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