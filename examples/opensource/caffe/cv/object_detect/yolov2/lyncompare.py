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
from excuter import lynxiInfer, CaffeInfer

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--caffe-model', type=str, default='./weights/yolov2.prototxt', help='caffe model path')
    parser.add_argument('--apu-model', type=str, default='./runtime/', help='apu model path')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[608, 608], help='image (h, w)')
    parser.add_argument('--loop', type=int, default=100, help='loop for test')
    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parser_args()

    frame_model_path = opt.caffe_model

    frame_model = CaffeInfer(opt.caffe_model, opt.caffe_model.replace('prototxt', 'caffemodel'))
    apu_model = lynxiInfer(opt.apu_model)

    input_shape = opt.imgsz

    mse_diff = 0.

    for i in range(opt.loop):
        input_data = np.random.randint(0, 255, [1, input_shape[0], input_shape[1], 3], dtype=np.uint8)
        frame_input = input_data.astype(np.float32)
        frame_input = frame_input.transpose(0, 3, 1, 2)
        frame_input = frame_input / 255.0
        # print(frame_input.shape)

        frame_out = frame_model(frame_input)
        apu_out = apu_model(input_data)

        mse_diff = mse_loss(torch.from_numpy(frame_out[0]), torch.from_numpy(apu_out[0]))

    print('caffe and apu output mse_loss avg: {} with loop: {}'.format(mse_diff/opt.loop, opt.loop))