from pathlib import Path
import argparse
import numpy as np

import torch
from torch.nn.functional import mse_loss

from tqdm import tqdm

import sys, os
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer

ROOT = FILE.parents[0] / 'OpenVINO-YOLOV4'  # YOLOv4 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

import tensorflow as tf
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'          # 关闭tensorflow打印

from utils import load_coco_names, get_boxes_and_inputs_pb, load_graph

def load_model(modelpath):

    weight = modelpath.replace('.weights', '.pb')
    if not Path(weight).exists():
        print('You should use lynxi_model_build.py to general tensorflow pb model first.')
        exit(-1)

    model = load_graph(weight)

    return model

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--weight', type=str, default='', help='tensorflow model')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640,640], help='input image size, h, w')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

@torch.no_grad()
def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    boxes, inputs = get_boxes_and_inputs_pb(framework_model)
    sess = tf.compat.v1.Session(graph=framework_model)

    mse_dif = 0.0
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)

        lynxi_out = lynxi_model(input)
        framework_out = sess.run(
                boxes, feed_dict={inputs: input_framework})

        # import pdb; pdb.set_trace()
        mse_dif += mse_loss(torch.from_numpy(lynxi_out[0]), torch.from_numpy(framework_out)).item()
    
    return mse_dif / num_loop

if __name__ == "__main__":
    args = parser_args()

    lynxi_model = lynxiInfer(args.model, args.device)
    
    model_name = Path(args.weight).stem

    framework_model = load_model(args.weight)

    mse_diff = model_compare(lynxi_model, framework_model, num_loop=10, mean=args.mean, variance=args.variance, imgsz=args.imgsz)
    
    model_name = str(Path(args.model).parents[0].stem)
    print('{} compare with torch, mse loss: {}'.format(model_name, mse_diff))