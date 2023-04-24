from pathlib import Path
import sys

import torch
from torch.nn.functional import mse_loss
import numpy as np

import argparse

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5_face root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, DarknetInfer

def add_post(output):
    output = [torch.from_numpy(x).view(1, 3, -1, x.shape[2] * x.shape[3]).permute(0, 1, 3, 2).contiguous() for x in output]
    output = torch.cat(output, 2)

    output[:, :, :, :2] = output[:, :, :, :2].sigmoid()
    output[:, :, :, 2:4] = output[:, :, :, 2:4].exp()
    output[:, :, :, 4:] = output[:, :, :, 4:].sigmoid()

    return output

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--darknet-model', type=str, default='./weights/yolov2.cfg', help='caffe model path')
    parser.add_argument('--apu-model', type=str, default='./runtime/', help='apu model path')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[608, 608], help='image (h, w)')
    parser.add_argument('--loop', type=int, default=100, help='loop for test')
    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parser_args()

    frame_model_path = opt.darknet_model

    frame_model = DarknetInfer(opt.darknet_model, opt.darknet_model.replace('cfg', 'weights'))
    apu_model = lynxiInfer(opt.apu_model)

    input_shape = opt.imgsz

    mse_diff = 0.

    for i in range(opt.loop):
        input_data = np.random.randint(0, 255, [1, input_shape[0], input_shape[1], 3], dtype=np.uint8)
        frame_input = input_data.astype(np.float32)
        frame_input = frame_input.transpose(0, 3, 1, 2)
        frame_input = frame_input / 255.0

        frame_out = frame_model(frame_input)
        apu_out = apu_model(input_data)

        apu_out = torch.cat([torch.from_numpy(x) for x in apu_out], 2)
        mse_diff = mse_loss(add_post(frame_out), apu_out)

    print('darknet and apu output mse_loss avg: {} with loop: {}'.format(mse_diff/opt.loop, opt.loop))