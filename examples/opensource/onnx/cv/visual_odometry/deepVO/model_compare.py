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

ROOT = FILE.parents[0] / 'DeepVO-pytorch'  # DeepVO-pytorch root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from params import par

from lynxi_model_build import load_model

TEST_GOLDEN = os.getenv('TEST_GOLDEN')  # for test

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--weight', type=str, default='', help='torch model')
    parser.add_argument('--input', type=str, default='./datasets/coco/images/val2017/000000567898.jpg', help='use real image to compare')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[184,608], help='input image size, h, w')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

@torch.no_grad()
def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[640, 640]):
    mse_dif = 0.0
    seq_len = int((par.seq_len[0]+par.seq_len[1])/2)
    batch_size = lynxi_model.batch_size
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (batch_size, seq_len, 3, par.img_h, par.img_w), dtype=np.uint8)
        input = input.astype(np.float32) / 255.0
        if par.minus_point_5:
            input -= 0.5
        input[:, :, 0, :, :] = (input[:, :, 0, :, :] - par.img_means[0]) / par.img_stds[0]
        input[:, :, 1, :, :] = (input[:, :, 1, :, :] - par.img_means[1]) / par.img_stds[1]
        input[:, :, 2, :, :] = (input[:, :, 2, :, :] - par.img_means[2]) / par.img_stds[2]

        lynxi_out = lynxi_model(input.astype(np.float16))[0]
        lynxi_out = torch.from_numpy(lynxi_out)
        framework_out = framework_model(torch.from_numpy(input))

        mse_dif += mse_loss(lynxi_out, framework_out).item()
    
    return mse_dif / num_loop

def read_from_image(input_path, inputshape=(640, 640), name='input.bin'):
    input = np.random.randint(0, 255, inputshape, dtype=np.uint8)

    input = input.astype(np.float32) / 255.0
    if par.minus_point_5:
        input -= 0.5
    input[:, 0, :, :] = (input[:, 0, :, :] - par.img_means[0]) / par.img_stds[0]
    input[:, 1, :, :] = (input[:, 1, :, :] - par.img_means[1]) / par.img_stds[1]
    input[:, 2, :, :] = (input[:, 2, :, :] - par.img_means[2]) / par.img_stds[2]

    return input.astype(np.float16)

def get_input(input='', name='input_uint8.bin', layout='NHWC', inputshape=[1, 224, 224, 3], is_rgb=False):
    # 判断输入二进制文件是否存在，读取是否正常
    if Path(name).exists():
        try:
            tmp_input = np.fromfile(name, dtype=np.float16)
            tmp_input = tmp_input.reshape(inputshape)
            return tmp_input
        except:
            # 读取文件失败，转而使用图片输入
            tmp_input = read_from_image(input, name=name, inputshape=inputshape[1:])

    else:
        tmp_input = read_from_image(input, name=name, inputshape=inputshape[1:])

    # repeat data to multi-batch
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
        framework_out = framework_model(torch.from_numpy(input_framework))
        if isinstance(framework_out, (list, tuple)):
            framework_out = torch.cat([x.flatten() for x in framework_out])
        framework_out = framework_out.detach().numpy()
        framework_out.tofile(str(name / framework_output_file))

    # 推理新编译生成物得到输出
    lynxi_out = lynxi_model(golden_input)[0]
    lynxi_out.tofile(str(name / apu_output_file))
    mse_diff = mse_loss(torch.from_numpy(lynxi_out).to(torch.float32).flatten(), torch.from_numpy(framework_out.flatten())).item()

    return mse_diff

def generator_save_name(model_name, framework='onnx', inputshape=[1, 224, 224, 3]):
    model_save_path = Path('./golden_test') / f'{framework}_{model_name}_b{inputshape[0]}_seq{inputshape[1]}_c{inputshape[2]}_h{inputshape[3]}_w{inputshape[4]}'
    model_save_path.mkdir(parents=True, exist_ok=True)
    return model_save_path

if __name__ == "__main__":
    args = parser_args()

    is_cover = TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1'

    lynxi_model = lynxiInfer(args.model, args.device, not is_cover)
    framework_model = load_model(args.weight)

    model_name = str(Path(args.model).parents[0].stem)
    build_version = str(Path(args.model).parents[1]).split('/')[-1]

    # 用于对比测试单张实际图片时编译生成物和原始框架输出差异
    if is_cover:
        arch = Path(args.weight).stem
        is_quant = 'quant' in model_name
        seq_len = int((par.seq_len[0]+par.seq_len[1])/2)
        inputshape = [lynxi_model.batch_size, seq_len, 3, par.img_h, par.img_w]
        save_path = generator_save_name(arch, inputshape=inputshape)
        mse_diff = model_compare_image(lynxi_model, framework_model, args.input, mean=args.mean, variance=args.variance, name=save_path, build_version=build_version, inputshape=inputshape, is_quant=is_quant)

    # 用于对比测试随机数输入时编译生成物和原始框架输出差异
    else:
        mse_diff = model_compare(lynxi_model, framework_model, num_loop=10, mean=args.mean, variance=args.variance, imgsz=args.imgsz)

    print('{} compare with framework, mse loss: {}'.format(model_name, mse_diff))