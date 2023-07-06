from pathlib import Path
import numpy as np
from tqdm import tqdm
import sys
import argparse
import torch
from torch.nn.functional import mse_loss


FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, onnxInfer


def merge_out(out):
    outputs = [torch.from_numpy(x) for x in out]
    outputs = [torch.cat([outputs[i+3], outputs[i]], -1) for i in range(len(outputs)//2)]    
    outputs = torch.cat(outputs, 1)
    return outputs

def compute_mse(lynxi_out, framework_out):
    lynxi_out = merge_out(lynxi_out)
    framework_out = merge_out(framework_out)
    mse_diff = mse_loss(lynxi_out, framework_out)
    return mse_diff

def model_compare(lynxi_model, framework_model, num_loop=100, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_diff = 0.0
    
    for _ in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)
        input_framework = (input_framework - np.array(mean, dtype=np.float32)) / np.array(variance, dtype=np.float32)
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input)
        framework_out = framework_model(input_framework)

        mse_diff += compute_mse(lynxi_out, framework_out)
    
    return mse_diff / num_loop

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx_model', type=str, default='scrfd.onnx', help='onnx model path')
    parser.add_argument('--lynxi_model', type=str, default='scrfd_Onnx_fp16_b1/Net_0', help='lynxi model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640, 640], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[127.5], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[128.0], help='norm std')
    parser.add_argument('--loop', type=int, default=100, help='loop for test')
    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parser_args()

    lynxi_model = lynxiInfer(opt.lynxi_model, opt.device)
    onnx_model = onnxInfer(opt.onnx_model)

    mse_diff = model_compare(lynxi_model, onnx_model, num_loop=opt.loop, mean=opt.mean, variance=opt.variance, imgsz=opt.imgsz)
    
    model_name = str(Path(opt.lynxi_model).parents[0].stem)
    print('{} compare with onnx, mse loss: {}'.format(model_name, mse_diff))