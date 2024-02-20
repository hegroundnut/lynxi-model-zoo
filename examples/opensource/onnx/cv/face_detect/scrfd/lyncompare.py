from pathlib import Path
import sys

import torch
from torch.nn.functional import mse_loss
import numpy as np
from tqdm import tqdm

import argparse

import onnxruntime
onnxruntime.set_default_logger_severity(3)

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5_face root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, onnxInfer

def run_multi_batch(onnx_model, input):
    onnx_out_nodes = len(onnx_model.getOutputNames())

    onnx_out = [[] for _ in range(onnx_out_nodes)]
    for b in range(input.shape[0]):
        tmp_out = onnx_model(input[b:b+1])
        for idx, oo in enumerate(tmp_out):
            onnx_out[idx].append(oo)
    for idx, node in enumerate(onnx_out):
        onnx_out[idx] = np.concatenate(onnx_out[idx])
    return onnx_out

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx-model', type=str, default='./models/genderage.onnx', help='onnx model path')
    parser.add_argument('--apu-model', type=str, default='./runtime/', help='apu model path')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[96, 96], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--batch_size', type=int, default=1, help='infer batch size')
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

    if len(opt.mean) == 1:
        opt.mean = (opt.mean[0], opt.mean[0], opt.mean[0])
    if len(opt.variance) == 1:
        opt.variance = (opt.variance[0], opt.variance[0], opt.variance[0])

    model_batch = apu_model.batch_size

    for i in tqdm(range(opt.loop)):
        input_data = np.random.randint(0, 255, [model_batch, input_shape[0], input_shape[1], 3], dtype=np.uint8)
        onnx_input = input_data.astype(np.float32)
        onnx_input = (onnx_input - np.array(opt.mean, dtype=np.float32)) / np.array(opt.variance, dtype=np.float32)
        onnx_input = onnx_input.transpose(0, 3, 1, 2)

        onnx_out = run_multi_batch(onnx_model, onnx_input)
        apu_out = apu_model(input_data)

        mse_diff_node = 0.

        for onnx_out_, apu_out_ in zip(onnx_out, apu_out):
            mse_diff_node += mse_loss(torch.from_numpy(onnx_out_), torch.from_numpy(apu_out_)).item()

        mse_diff += (mse_diff_node / len(onnx_out_))

    print('onnx and apu output mse_loss avg: {} with loop: {}'.format(mse_diff/opt.loop, opt.loop))