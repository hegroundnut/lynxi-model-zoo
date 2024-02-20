import sys
import torch
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path
from torch.nn.functional import mse_loss

FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, onnxInfer

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='lynxi model path')
    parser.add_argument('--onnxmodel', type=str, default='', help='onnx model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[224, 224], help='image (h, w)')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):
    num_feas = len(lynxi_out)
    mse_diff = 0.0

    for i in range(num_feas):
        mse_diff += mse_loss(torch.from_numpy(lynxi_out[i]), torch.from_numpy(framework_out[i])).item()

    return mse_diff / num_feas

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_dif = 0.0
    model_batch = lynxi_model.batch_size
    for n in tqdm(range(num_loop)):
        input_ = np.random.randint( 0, 255, (model_batch, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input_.astype(np.float32)
        input_framework -= mean
        input_framework /= variance
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input_)
        framework_out = framework_model(input_framework)

        mse_dif += compute_mse(lynxi_out, framework_out)
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    lynxi_model = lynxiInfer(args.model, args.device)
    onnx_model = onnxInfer(args.onnxmodel)

    mse_diff = model_compare(
        lynxi_model, 
        onnx_model, 
        num_loop=100,
        mean=args.mean, 
        variance=args.variance,
        imgsz=args.imgsz,
        )
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))
