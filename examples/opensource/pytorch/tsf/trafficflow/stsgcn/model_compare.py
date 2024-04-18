import sys, os
import torch
import argparse

import numpy as np
from pathlib import Path
from torch.nn.functional import mse_loss

FILE = Path(__file__).resolve()

ROOT = FILE.parents[0]

if str(ROOT / 'STSGCN_Pytorch') not in sys.path:
    sys.path.append(str(ROOT / 'STSGCN_Pytorch'))

if str(ROOT.parents[5] / 'python') not in sys.path:
    sys.path.append(str(ROOT.parents[5] / 'python'))

from excuter import lynxiInfer
TEST_GOLDEN = os.getenv('TEST_GOLDEN')  # for test

from utils import load_model, get_dataloader, get_inputs_dict

ROOT = Path(os.path.relpath(ROOT / 'STSGCN_Pytorch', Path.cwd()))

def compute_mae(result_lyn, result_pt):
    mae = np.abs(np.subtract(result_lyn, result_pt).astype('float32'))
    return np.mean(mae)

def get_lyngor_model(lyngor_model_path, is_cover=True):
    DLModel = lynxiInfer(lyngor_model_path, cover_type=is_cover)

    return DLModel

def get_torch_model(torch_model_path, model_config):
    model = load_model(torch_model_path, model_config)

    return model

@torch.no_grad()
def model_compare(lyngor_model, torch_model, model_config, batch_size=1, num_loop=1):
    mae_dif = 0.0
    scaler = get_dataloader(model_config, batch_size)['scaler']
    input_dict = list(get_inputs_dict(model_config)['data'])
    input_dict[0] = batch_size

    for n in range(num_loop):
        input_ids = np.random.randint(0, 100, input_dict, dtype=np.int32)

        input_data_lyn = input_ids.astype('float32')
        
        input_ids = scaler.transform(input_ids)     
        input_ids = torch.Tensor(input_ids)
        predicted = torch_model(input_ids)

        result_lyn = lyngor_model(input_data_lyn)[0]

        result_pt = predicted.detach().numpy()

        mae_dif += compute_mae(result_lyn, result_pt)     
    return mae_dif / num_loop

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', type=str, default='', help='model config path(s)')
    parser.add_argument('--model', type=str, default='', help='lyngor model path')
    parser.add_argument('--torchmodel', type=str, default='', help='torch model path')
    parser.add_argument('--input', type=str, default='./datasets/coco/images/val2017/000000567898.jpg', help='use real image to compare')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    args = parser.parse_args()
    return args

def read_from_image(datas, inputshape=(1, 3, 640, 640), name='input.bin'):
    datas_loader = datas['test_loader'].get_iterator()
    inputs = list(iter(datas_loader))[0][0]

    inputs = datas['scaler'].inverse_transform(inputs).astype('float32')

    return inputs

def get_input(input='', name='input_uint8.bin', layout='NHWC', inputshape=[1, 224, 224, 3], is_rgb=False):
    datas = get_dataloader(input, inputshape[0])
    # 判断输入二进制文件是否存在，读取是否正常
    if Path(name).exists():
        try:
            tmp_input = np.fromfile(name, dtype=np.float32)
            tmp_input = tmp_input.reshape(inputshape)
            return tmp_input, datas['scaler']
        except:
            # 读取文件失败，转而使用图片输入
            tmp_input = read_from_image(datas, name=name, inputshape=inputshape)

    else:
        tmp_input = read_from_image(datas, name=name, inputshape=inputshape)

    # repeat data to multi-batch
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    # 存储已处理好的输入
    tmp_input.tofile(name)
    return tmp_input, datas['scaler']

def model_compare_image(lynxi_model, framework_model, input='', mean=[0.0], variance=[1.0], name=None, build_version=None, inputshape=[1, 224, 224, 3], is_quant=False):
    apu_input_file = f'input_{lynxi_model.inputs_type[0]}.bin'
    apu_output_file = f"output{'_quant' if is_quant else ''}_float16_{build_version}.bin"
    framework_output_file = 'output_framework.bin'
    golden_input, scaler = get_input(input, str(name / apu_input_file), inputshape=inputshape)

    # 判断框架输出文件是否存在，如果存在则直接使用，不存在时利用输入再次推理生成
    if (name / framework_output_file).exists():
        framework_out = np.fromfile(str(name / framework_output_file), dtype=np.float32)
    else:
        frame_in = scaler.transform(golden_input)
        framework_out = framework_model(torch.Tensor(frame_in))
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
    model_save_path = Path('./golden_test') / f'{framework}_{model_name}_b{inputshape[0]}_c{inputshape[1]}_h{inputshape[2]}_w{inputshape[3]}'
    model_save_path.mkdir(parents=True, exist_ok=True)
    return model_save_path

if __name__ == "__main__":
    opt = parser_args()
    is_cover = TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1'

    torch_model = get_torch_model(opt.torchmodel, opt.model_config)
    lyngor_model = get_lyngor_model(opt.model, not is_cover)
    opt.batch_size = lyngor_model.batch_size

    model_name = str(Path(opt.model).parents[0].stem)
    build_version = str(Path(opt.model).parents[1]).split('/')[-1]

    # 用于对比测试单张实际图片时编译生成物和原始框架输出差异
    if is_cover:
        arch = Path(opt.torchmodel).stem
        is_quant = 'quant' in model_name
        inputshape = list(get_inputs_dict(opt.model_config)['data'])
        inputshape[0] = opt.batch_size
        save_path = generator_save_name(arch, inputshape=inputshape)
        mse_diff = model_compare_image(lyngor_model, torch_model, opt.model_config, name=save_path, build_version=build_version, inputshape=inputshape, is_quant=is_quant)

    # 用于对比测试随机数输入时编译生成物和原始框架输出差异
    else:
        mse_diff = model_compare(lyngor_model, torch_model, opt.model_config, opt.batch_size, num_loop=100)

    print('{} compare with framework, mse loss: {}'.format(model_name, mse_diff))