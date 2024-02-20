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
from excuter import lynxiInfer, onnxInfer

def gender_age_post(pred):
    gender = np.argmax(pred[:, :2])
    age = np.round(pred[:, 2]*100).astype(np.int32)
    return gender, age

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx-model', type=str, default='./models/genderage.onnx', help='onnx model path')
    parser.add_argument('--apu-model', type=str, default='./runtime/', help='apu model path')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[96, 96], help='image (h, w)')
    parser.add_argument('--loop', type=int, default=100, help='loop for test')
    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parser_args()

    onnx_model_path = opt.onnx_model

    onnx_model = onnxInfer(opt.onnx_model)
    apu_model = lynxiInfer(opt.apu_model)

    input_shape = opt.imgsz

    mse_diff = 0.

    model_batch = apu_model.batch_size
    for i in range(opt.loop):
        input_data = np.random.randint(0, 255, [model_batch, input_shape[0], input_shape[1], 3], dtype=np.uint8)
        onnx_input = input_data.astype(np.float32)
        onnx_input = onnx_input.transpose(0, 3, 1, 2)
        print(onnx_input.shape)

        onnx_out = onnx_model(onnx_input)
        apu_out = apu_model(input_data)

        gender_onnx, age_onnx = gender_age_post(onnx_out[0])
        gender_apu, age_apu = gender_age_post(apu_out[0])
        print("[{}] gender: {}, age: {}".format("onnx", gender_onnx, age_onnx))
        print("[{}] gender: {}, age: {}".format("apu", gender_apu, age_apu))

        mse_diff += mse_loss(torch.from_numpy(onnx_out[0]), torch.from_numpy(apu_out[0])).item()

    print('onnx and apu output mse_loss avg: {} with loop: {}'.format(mse_diff/opt.loop, opt.loop))