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
from excuter import lynxiInfer, torchInfer

TEST_GOLDEN = os.getenv('TEST_GOLDEN')  # for test

ROOT = FILE.parents[0] / 'Chinese_license_plate_detection_recognition'  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH

from models.experimental import attempt_load

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--torchmodel', type=str, default='', help='torch model path')
    parser.add_argument('--input', type=str, default='./datasets/val_detect/blue/0397-0_1-227&383_495&507-495&503_231&507_227&387_491&383-0_0_26_17_27_32_32-207-9.jpg', help='use real image to compare')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='image (h, w)')

    args = parser.parse_args()
    return args

def merge_out(out):
    outputs = [torch.from_numpy(x) for x in out]
    outputs = torch.cat([x.reshape(x.shape[0], -1, x.shape[-1]).contiguous() for x in outputs], 1)
    return outputs

def compute_mse(lynxi_out, framework_out):
    lynxi_out = merge_out(lynxi_out)

    mse_diff = mse_loss(lynxi_out, framework_out).item()

    return mse_diff

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[1.0], imgsz=[384, 640]):
    mse_dif = 0.0
    batch_size = lynxi_model.batch_size
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (batch_size, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)
        input_framework /= variance
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input)

        framework_out, _ = framework_model(torch.from_numpy(input_framework))
        if len(lynxi_out) == 1:
            mse_dif += mse_loss(torch.from_numpy(lynxi_out[0]), framework_out).item()
        else:
            mse_dif += compute_mse(lynxi_out, framework_out)
    
    return mse_dif / num_loop

def model_compare_torch(torchscript_model, framework_model, variance=[1.0], imgsz=[640, 640]):

    input = np.random.randint(0, 255, (1, imgsz[0], imgsz[1], 3), dtype=np.uint8)
    input_framework = input.astype(np.float32)
    input_framework /= variance
    input_framework = input_framework.transpose(0, 3, 1, 2)

    in_ = torch.from_numpy(input_framework)
    torchscript_out = torchscript_model(in_)
    framework_out, _ = framework_model(in_)

    if isinstance(torchscript_out, tuple):
        torchscript_out = torch.cat([x.reshape(x.shape[0], -1, x.shape[-1]).contiguous() for x in torchscript_out], 1)
    mse_dif = mse_loss(torchscript_out, framework_out).item()
    
    return mse_dif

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
        framework_out, _ = framework_model(torch.from_numpy(input_framework))
        if isinstance(framework_out, (list, tuple)):
            framework_out = torch.cat([x.flatten() for x in framework_out])
        framework_out = framework_out.detach().numpy()
        framework_out.tofile(str(name / framework_output_file))

    # 推理新编译生成物得到输出
    lynxi_out = lynxi_model(golden_input)[0]
    lynxi_out.tofile(str(name / apu_output_file))
    mse_diff = mse_loss(torch.from_numpy(lynxi_out).to(torch.float32).flatten(), torch.from_numpy(framework_out.flatten())).item()

    return mse_diff

def generator_save_name(model_name, framework='pytorch', inputshape=[1, 224, 224, 3]):
    model_save_path = Path('./golden_test') / f'{framework}_{model_name}_b{inputshape[0]}_h{inputshape[1]}_w{inputshape[2]}_c{inputshape[3]}'
    model_save_path.mkdir(parents=True, exist_ok=True)
    return model_save_path

if __name__ == "__main__":
    args = parser_args()

    is_cover = TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1'

    lynxi_model = lynxiInfer(args.model, args.device, not is_cover)

    pt_model = attempt_load(args.torchmodel, map_location=torch.device('cpu'))
    # delattr(pt_model.model[-1], 'anchor_grid')
    # pt_model.model[-1].anchor_grid=[torch.zeros(1)] * 3 # nl=3 number of detection layers
    pt_model.model[-1].lynxi_compile = False
    # pt_model.eval()

    torch_model = attempt_load(args.torchmodel, map_location=torch.device('cpu'))
    # delattr(pt_model.model[-1], 'anchor_grid')
    # pt_model.model[-1].anchor_grid=[torch.zeros(1)] * 3 # nl=3 number of detection layers
    # torch_model.eval()
    torch_model.model[-1].lynxi_compile = True

    torch_diff = model_compare_torch(torch_model, pt_model, variance=args.variance)
    print('torch diff with before change coede with after: {}'.format(torch_diff))

    model_name = str(Path(args.model).parents[0].stem)
    build_version = str(Path(args.model).parents[1]).split('/')[-1]

    # 用于对比测试单张实际图片时编译生成物和原始框架输出差异
    if is_cover:
        arch = Path(args.torchmodel).stem
        is_quant = 'quant' in model_name
        inputshape = [lynxi_model.batch_size, args.img_size[0], args.img_size[1], 3]
        save_path = generator_save_name(arch, inputshape=inputshape)
        mse_diff = model_compare_image(lynxi_model, pt_model, args.input, mean=args.mean, variance=args.variance, name=save_path, build_version=build_version, inputshape=inputshape, is_quant=is_quant)

    # 用于对比测试随机数输入时编译生成物和原始框架输出差异
    else:
        mse_diff = model_compare(lynxi_model, pt_model, num_loop=100, mean=args.mean, variance=args.variance, imgsz=args.img_size)

    print('{} compare with framework, mse loss: {}'.format(model_name, mse_diff))