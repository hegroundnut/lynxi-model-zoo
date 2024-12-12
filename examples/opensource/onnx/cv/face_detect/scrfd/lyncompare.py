from pathlib import Path
import sys, os

import torch
from torch.nn.functional import mse_loss
import numpy as np
from tqdm import tqdm

import argparse

import onnxruntime
onnxruntime.set_default_logger_severity(3)
TEST_GOLDEN = os.getenv('TEST_GOLDEN')  # for test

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
    parser.add_argument('--input', type=str, default='./datasets/WIDER_val/images/0--Parade/0_Parade_marchingband_1_104.jpg', help='use real image to compare')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[96, 96], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--batch_size', type=int, default=1, help='infer batch size')
    parser.add_argument('--loop', type=int, default=100, help='loop for test')
    opt = parser.parse_args()
    return opt

def model_compare(apu_model, onnx_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_diff = 0.

    model_batch = apu_model.batch_size
    for i in range(num_loop):
        input_data = np.random.randint(0, 255, [model_batch, imgsz[0], imgsz[1], 3], dtype=np.uint8)
        onnx_input = input_data.astype(np.float32)
        onnx_input = (onnx_input - np.array(mean, dtype=np.float32)) / np.array(variance, dtype=np.float32)
        onnx_input = onnx_input.transpose(0, 3, 1, 2)

        onnx_out = run_multi_batch(onnx_model, onnx_input)
        apu_out = apu_model(input_data)

        for onnx_out_, apu_out_ in zip(onnx_out, apu_out):
            mse_diff += mse_loss(torch.from_numpy(onnx_out_), torch.from_numpy(apu_out_)).item()
        mse_diff /= len(apu_out)

    return mse_diff / num_loop

def read_from_image(input_path, resize_size=(640, 640), name='input.bin'):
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
        input_framework -= mean
        input_framework /= variance
        input_framework = input_framework.transpose(0, 3, 1, 2)
        framework_out = run_multi_batch(framework_model, input_framework)
        if isinstance(framework_out, (list, tuple)):
            framework_out = np.concatenate([x.flatten() for x in framework_out])
        framework_out.tofile(str(name / framework_output_file))

    # 推理新编译生成物得到输出
    lynxi_out = lynxi_model(golden_input)
    lynxi_out = np.concatenate([x.flatten() for x in lynxi_out])
    lynxi_out.tofile(str(name / apu_output_file))
    mse_diff = mse_loss(torch.from_numpy(lynxi_out).to(torch.float32).flatten(), torch.from_numpy(framework_out.flatten())).item()

    return mse_diff

def generator_save_name(model_name, framework='onnx', inputshape=[1, 224, 224, 3]):
    model_save_path = Path('./golden_test') / f'{framework}_{model_name}_b{inputshape[0]}_h{inputshape[1]}_w{inputshape[2]}_c{inputshape[3]}'
    model_save_path.mkdir(parents=True, exist_ok=True)
    return model_save_path

if __name__ == '__main__':
    opt = parser_args()

    is_cover = TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1'

    onnx_model_path = opt.onnx_model

    onnx_model = onnxInfer(opt.onnx_model)
    apu_model = lynxiInfer(opt.apu_model, cover_type=not is_cover)

    if len(opt.mean) == 1:
        opt.mean = (opt.mean[0], opt.mean[0], opt.mean[0])
    if len(opt.variance) == 1:
        opt.variance = (opt.variance[0], opt.variance[0], opt.variance[0])

    model_name = str(Path(opt.apu_model).parents[0].stem)
    build_version = str(Path(opt.apu_model).parents[1]).split('/')[-1]

    # 用于对比测试单张实际图片时编译生成物和原始框架输出差异
    if is_cover:
        arch = Path(opt.onnx_model).stem
        is_quant = 'quant' in model_name
        inputshape = [apu_model.batch_size, opt.imgsz[0], opt.imgsz[1], 3]
        save_path = generator_save_name(arch, inputshape=inputshape)
        mse_diff = model_compare_image(apu_model, onnx_model, opt.input, mean=opt.mean, variance=opt.variance, name=save_path, build_version=build_version, inputshape=inputshape, is_quant=is_quant)

    # 用于对比测试随机数输入时编译生成物和原始框架输出差异
    else:
        mse_diff = model_compare(apu_model, onnx_model, num_loop=100, mean=opt.mean, variance=opt.variance, imgsz=opt.imgsz)

    print('{} compare with framework, mse loss: {}'.format(model_name, mse_diff))