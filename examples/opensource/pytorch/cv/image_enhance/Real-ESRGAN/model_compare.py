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

TEST_GOLDEN = os.getenv('TEST_GOLDEN')  # for test

CODE_ROOT = FILE.parent / 'Real-ESRGAN'
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))  # add CODE_ROOT to PATH

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
except Exception as e:
    if isinstance(e, ModuleNotFoundError) and not "functional_tensor" in str(e):
        raise e
    import site
    import re
    pkg_root = site.getsitepackages()[0]
    basicsr_pkg_file = os.path.join(pkg_root, 'basicsr', 'data', 'degradations.py')
    if os.path.exists(basicsr_pkg_file):
        # 读取文件内容
        with open(basicsr_pkg_file, 'r') as file:
            file_content = file.read()

        # 使用正则表达式进行替换
        new_content = re.sub(
            r'from torchvision\.transforms\.functional_tensor import rgb_to_grayscale',
            '# from torchvision.transforms.functional_tensor import rgb_to_grayscale\\nfrom torchvision.transforms.functional import rgb_to_grayscale',
            file_content
        )

        try:
            # 将新内容写回文件
            with open(basicsr_pkg_file, 'w') as file:
                file.write(new_content)
        except:
            raise f"I have no right to modify the file, please modify by yourself like that:\n \
                File: {basicsr_pkg_file}\n \
                modify: line:8\n \
                    from torchvision.transforms.functional_tensor import rgb_to_grayscale\n \
                    change to:\n \
                    from torchvision.transforms.functional import rgb_to_grayscale"
        from basicsr.archs.rrdbnet_arch import RRDBNet
    else:
        raise FileNotFoundError(f'basicsr does not install, please check your python site packages')

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--weight', type=str, default='', help='torch model')
    parser.add_argument('--input', type=str, default='', help='use real image to compare')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[256, 256], help="input image size")
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[255.0], help='norm std')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):
    num = len(lynxi_out)
    mse_diff = 0.0
    for out0, out1 in zip(lynxi_out, framework_out):
        mse_diff += mse_loss(torch.from_numpy(out0), out1).item()

    return mse_diff / num

def model_compare(lynxi_model, framework_model, num_loop=1000, mean=[0.0], variance=[255.0], imgsz=[256, 256]):
    mse_dif = 0.0

    batch_size = lynxi_model.batch_size
    for n in tqdm(range(num_loop)):
        input = np.random.randint(0, 255, (batch_size, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_framework = input.astype(np.float32)
        input_framework /= variance
        input_framework = input_framework.transpose(0, 3, 1, 2)

        lynxi_out = lynxi_model(input)
        framework_out = framework_model(torch.from_numpy(input_framework))

        mse_dif += compute_mse(lynxi_out[0], framework_out)
    
    return mse_dif / num_loop

def read_from_image(input_path, resize_size=(640, 640), name='input.bin'):
    input = np.random.randint(0, 255, (*resize_size, 3), dtype=np.uint8)

    return input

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
    golden_input = get_input(input, str(name / apu_input_file), inputshape=inputshape, is_rgb=False)

    # 判断框架输出文件是否存在，如果存在则直接使用，不存在时利用输入再次推理生成
    if (name / framework_output_file).exists():
        framework_out = np.fromfile(str(name / framework_output_file), dtype=np.float32)
    else:
        input_framework = golden_input.astype(np.float32)
        input_framework -= mean
        input_framework /= variance
        input_framework = input_framework.transpose(0, 3, 1, 2)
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

def generator_save_name(model_name, framework='pytorch', inputshape=[1, 224, 224, 3]):
    model_save_path = Path('./golden_test') / f'{framework}_{model_name}_b{inputshape[0]}_h{inputshape[1]}_w{inputshape[2]}_c{inputshape[3]}'
    model_save_path.mkdir(parents=True, exist_ok=True)
    return model_save_path

if __name__ == "__main__":
    args = parser_args()

    is_cover = TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1'

    lynxi_model = lynxiInfer(args.model, args.device, not is_cover)

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
    model.load_state_dict(torch.load(args.weight, map_location=torch.device('cpu'))["params_ema"], strict=True) 
    model.eval()

    model_name = str(Path(args.model).parents[0].stem)
    build_version = str(Path(args.model).parents[1]).split('/')[-1]

    # 用于对比测试单张实际图片时编译生成物和原始框架输出差异
    if is_cover:
        arch = Path(args.weight).stem
        is_quant = 'quant' in model_name
        inputshape = [lynxi_model.batch_size, *args.imgsz, 3]
        save_path = generator_save_name(arch, inputshape=inputshape)
        mse_diff = model_compare_image(lynxi_model, model, args.input, mean=args.mean, variance=args.variance, name=save_path, build_version=build_version, inputshape=inputshape, is_quant=is_quant)

    # 用于对比测试随机数输入时编译生成物和原始框架输出差异
    else:
        mse_diff = model_compare(lynxi_model, model, num_loop=100, mean=args.mean, variance=args.variance, imgsz=args.imgsz)

    print('{} compare with framework, mse loss: {}'.format(model_name, mse_diff))