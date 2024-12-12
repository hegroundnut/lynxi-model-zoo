from pathlib import Path
import sys

import torch
from torch.nn.functional import mse_loss
import numpy as np
from tqdm import tqdm

import argparse

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5_face root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, DarknetInfer

def run_multi_batch(model, input):
    caffe_out_nodes = len(model.output_names)

    caffe_out = [[] for _ in range(caffe_out_nodes)]
    for b in range(input.shape[0]):
        tmp_out = model(input[b:b+1])
        for idx, oo in enumerate(tmp_out):
            caffe_out[idx].append(oo)
    for idx, node in enumerate(caffe_out):
        caffe_out[idx] = np.concatenate(node)
    return caffe_out

import os
TEST_GOLDEN = os.getenv('TEST_GOLDEN')  # for test

def add_post(output):
    output = [torch.from_numpy(x).view(x.shape[0], 3, -1, x.shape[2] * x.shape[3]).permute(0, 1, 3, 2).contiguous() for x in output]
    output = torch.cat(output, 2)

    output[:, :, :, :2] = output[:, :, :, :2].sigmoid()
    output[:, :, :, 2:4] = output[:, :, :, 2:4].exp()
    output[:, :, :, 4:] = output[:, :, :, 4:].sigmoid()

    return output

def model_compare(apu_model, framework_model, num_loop=1000, input_shape=[608, 608], mean=[0.0], variance=[1.0]):
    mse_diff = 0.

    batch_size = apu_model.batch_size
    for i in range(num_loop):
        input_data = np.random.randint(0, 255, [batch_size, input_shape[0], input_shape[1], 3], dtype=np.uint8)
        frame_input = input_data.astype(np.float32)
        frame_input = frame_input.transpose(0, 3, 1, 2)
        frame_input = frame_input / 255.0

        frame_out = run_multi_batch(framework_model, frame_input)
        apu_out = apu_model(input_data)
        apu_out = torch.cat([torch.from_numpy(x) for x in apu_out], 2)

        mse_diff += mse_loss(apu_out, add_post(frame_out)).item()
    return mse_diff / num_loop

def read_from_image(input_path, resize_size=(608, 608), name='input.bin'):
    import cv2
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)    
    img_w, img_h = img.shape[1], img.shape[0]
    w, h = resize_size[0], resize_size[1]
    new_w = int(img_w * min(w/img_w, h/img_h))
    new_h = int(img_h * min(w/img_w, h/img_h))
    resized_image = cv2.resize(img, (new_w,new_h), interpolation = cv2.INTER_CUBIC)
    
    canvas = np.full((resize_size[1], resize_size[0], 3), 128)

    canvas[(h-new_h)//2:(h-new_h)//2 + new_h,(w-new_w)//2:(w-new_w)//2 + new_w,  :] = resized_image

    return canvas.astype(np.uint8)

def get_input(input='', name='input_uint8.bin', layout='NHWC', inputshape=[1, 224, 224, 3], is_rgb=False):
    # 判断输入二进制文件是否存在，读取是否正常
    if Path(name).exists():
        try:
            tmp_input = np.fromfile(name, dtype=np.uint8)
            tmp_input = tmp_input.reshape(inputshape)
            return tmp_input
        except:
            # 读取文件失败，转而使用图片输入
            tmp_input = read_from_image(input, name=name, resize_size=(inputshape[2], inputshape[1]))

    else:
        tmp_input = read_from_image(input, name=name, resize_size=(inputshape[2], inputshape[1]))

    # repeat data to multi-batch
    if is_rgb:
        tmp_input = tmp_input[:, :, ::-1]   # BGR2RGB
    batch_input = tmp_input[None, ...].repeat(inputshape[0], axis=0)
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    # 存储已处理好的输入
    batch_input.tofile(name)
    return batch_input

def model_compare_image(lynxi_model, framework_model, input='', mean=[0.0], variance=[1.0], name=None, build_version=None, inputshape=[1, 224, 224, 3], is_quant=False):
    apu_input_file = f'input_{lynxi_model.inputs_type[0]}.bin'
    apu_output_file = f"output{'_quant' if is_quant else ''}_float16_{build_version}.bin"
    framework_output_file = 'output_framework.bin'
    golden_input = get_input(input, str(name / apu_input_file), inputshape=inputshape, is_rgb=True)

    # 判断框架输出文件是否存在，如果存在则直接使用，不存在时利用输入再次推理生成
    if (name / framework_output_file).exists():
        framework_out = np.fromfile(str(name / framework_output_file), dtype=np.float32)
    else:
        input_framework = golden_input.astype(np.float32)
        input_framework[:, :, :, 0] = (input_framework[:, :, :, 0] - mean[0]) / variance[0]
        input_framework[:, :, :, 1] = (input_framework[:, :, :, 1] - mean[1]) / variance[0]
        input_framework[:, :, :, 2] = (input_framework[:, :, :, 2] - mean[2]) / variance[0]
        input_framework = input_framework.transpose(0, 3, 1, 2)
        framework_out = run_multi_batch(framework_model, input_framework)
        framework_out = add_post(framework_out).detach().numpy()
        framework_out.tofile(str(name / framework_output_file))

    # 推理新编译生成物得到输出
    lynxi_out = lynxi_model(golden_input)
    lynxi_out = np.concatenate(lynxi_out, axis=2)
    lynxi_out.tofile(str(name / apu_output_file))
    mse_diff = mse_loss(torch.from_numpy(lynxi_out).to(torch.float32).flatten(), torch.from_numpy(framework_out.flatten())).item()

    return mse_diff

def generator_save_name(model_name, framework='caffe', inputshape=[1, 224, 224, 3]):
    model_save_path = Path('./golden_test') / f'{framework}_{model_name}_b{inputshape[0]}_h{inputshape[1]}_w{inputshape[2]}_c{inputshape[3]}'
    model_save_path.mkdir(parents=True, exist_ok=True)
    return model_save_path

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--darknet-model', type=str, default='./weights/yolov2.cfg', help='caffe model path')
    parser.add_argument('--apu-model', type=str, default='./runtime/', help='apu model path')
    parser.add_argument('--input', type=str, default='./datasets/coco/images/val2017/000000567898.jpg', help='use real image to compare')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[608, 608], help='image (h, w)')
    parser.add_argument('--loop', type=int, default=100, help='loop for test')
    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parser_args()
    is_cover = TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1'

    frame_model_path = opt.darknet_model

    frame_model = DarknetInfer(opt.darknet_model, opt.darknet_model.replace('cfg', 'weights'))
    apu_model = lynxiInfer(opt.apu_model, cover_type=not is_cover)

    model_name = str(Path(opt.apu_model).parents[0].stem)
    build_version = str(Path(opt.apu_model).parents[1]).split('/')[-1]

    # 用于对比测试单张实际图片时编译生成物和原始框架输出差异
    if TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1':
        arch = Path(opt.darknet_model).stem
        is_quant = 'quant' in model_name
        inputshape = [apu_model.batch_size, opt.imgsz[0], opt.imgsz[1], 3]
        save_path = generator_save_name(arch, inputshape=inputshape)
        mse_diff = model_compare_image(apu_model, frame_model, opt.input, mean=[0.0, 0.0, 0.0], variance=[255.0], name=save_path, build_version=build_version, inputshape=inputshape, is_quant=is_quant)

    # 用于对比测试随机数输入时编译生成物和原始框架输出差异
    else:
        mse_diff = model_compare(apu_model, frame_model, opt.loop, opt.imgsz)

    print('{} compare with framework, mse loss: {}'.format(model_name, mse_diff))