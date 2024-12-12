import torch
import lyngor
import numpy as np
import tqdm
import argparse
from transformers import BertModel 

from torch.nn.functional import mse_loss
from pathlib import Path
import sys, os
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer

TEST_GOLDEN = os.getenv('TEST_GOLDEN')  # for test

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lyngor_model_path', type=str, default='', help='lyngor model path')
    parser.add_argument('--torch_model_path', type=str, default='', help='torch model path')
    parser.add_argument('--input', type=str, default='', help='use real image to compare')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--max_seq_length', type=int, default=128, help='The max length of input sequence!')
    parser.add_argument('--max_token_index', type=int, default=30522, help='The max length of input sequence!')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):
    mse_diff = mse_loss(torch.from_numpy(lynxi_out), torch.from_numpy(framework_out)).item()
    return mse_diff

def get_torch_model(torch_model_path):
    model = BertModel.from_pretrained(opt.torch_model_path)
    model.config.return_dict = False
    model.eval()
    return model

def get_lyngor_model(lyngor_model_path, is_cover=True):
    model = lynxiInfer(model_path=lyngor_model_path, cover_type=is_cover)
    return model

def model_compare(lyngor_model, torch_model, max_token_index, seq_length=128, batch_size=1, num_loop=1):
    mse_dif = 0.0

    for n in tqdm.tqdm(range(num_loop)):
        input_ids = np.random.randint(0, max_token_index, (batch_size, seq_length), dtype=np.int16)
        attention_mask = np.random.randint(0, 2, (batch_size, seq_length), dtype=np.int16)
        token_type_ids = np.random.randint(0, 2, (batch_size, seq_length), dtype=np.int16)
        
        tmp_input = np.concatenate([input_ids, token_type_ids, attention_mask])
        lyn_out = lyngor_model(tmp_input)

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)
        predicted = torch_model(input_ids, attention_mask, token_type_ids)

        gap = 0.0
        for i in range(len(lyn_out)):
            gap += compute_mse(lyn_out[i], predicted[i].detach().numpy())

        mse_dif += (gap/len(lyn_out))
    return (mse_dif/num_loop)

def read_from_image(input_path, max_token_index=100, resize_size=(640, 640), name='input.bin'):
    np.random.seed(0)
    input_ids = np.random.randint(0, max_token_index, resize_size, dtype=np.int16)
    attention_mask = np.random.randint(0, 2, resize_size, dtype=np.int16)
    token_type_ids = np.random.randint(0, 2, resize_size, dtype=np.int16)
    return input_ids, token_type_ids, attention_mask

def get_input(input='', name='input_uint8.bin', layout='NHWC', inputshape=[1, 224, 224, 3], is_rgb=False, max_token_index=100):
    # 判断输入二进制文件是否存在，读取是否正常
    if Path(name).exists():
        try:
            total = np.prod(np.array(inputshape))
            tmp_input = np.fromfile(name, dtype=np.int16)
            input_ids = tmp_input[:total].reshape(inputshape)
            token_type_ids = tmp_input[total:2*total].reshape(inputshape)
            attention_mask = tmp_input[2*total:].reshape(inputshape)
            return input_ids, token_type_ids, attention_mask
        except:
            # 读取文件失败，转而使用图片输入
            tmp_input = read_from_image(input, name=name, resize_size=inputshape, max_token_index=max_token_index)

    else:
        tmp_input = read_from_image(input, name=name, resize_size=inputshape, max_token_index=max_token_index)

    Path(name).parent.mkdir(parents=True, exist_ok=True)
    # 存储已处理好的输入
    np.concatenate(tmp_input).tofile(name)
    return tmp_input

def model_compare_image(lynxi_model, framework_model, input='', mean=[0.0], variance=[1.0], name=None, build_version=None, inputshape=[1, 224, 224, 3], is_quant=False, max_token_index=100):
    apu_input_file = f'input_{lynxi_model.inputs_type[0]}.bin'
    apu_output_file = f"output{'_quant' if is_quant else ''}_float16_{build_version}.bin"
    framework_output_file = 'output_framework.bin'
    golden_input = get_input(input, str(name / apu_input_file), inputshape=inputshape, is_rgb=True, max_token_index=max_token_index)

    # 判断框架输出文件是否存在，如果存在则直接使用，不存在时利用输入再次推理生成
    if (name / framework_output_file).exists():
        framework_out = np.fromfile(str(name / framework_output_file), dtype=np.float32)
    else:
        input_ids = torch.tensor(golden_input[0], dtype=torch.long)
        attention_mask = torch.tensor(golden_input[2], dtype=torch.long)
        token_type_ids = torch.tensor(golden_input[1], dtype=torch.long)
        framework_out = framework_model(input_ids, attention_mask, token_type_ids)
        if isinstance(framework_out, (list, tuple)):
            framework_out = torch.cat([x.flatten() for x in framework_out])
        framework_out = framework_out.detach().numpy()
        framework_out.tofile(str(name / framework_output_file))

    # 推理新编译生成物得到输出
    lynxi_out = lynxi_model(np.concatenate(golden_input))
    lynxi_out = np.concatenate([x.flatten() for x in lynxi_out])
    lynxi_out.tofile(str(name / apu_output_file))
    mse_diff = mse_loss(torch.from_numpy(lynxi_out).to(torch.float32).flatten(), torch.from_numpy(framework_out.flatten())).item()

    return mse_diff

def generator_save_name(model_name, framework='pytorch', inputshape=[1, 224, 224, 3]):
    model_save_path = Path('./golden_test') / f'{framework}_{model_name}_b{inputshape[0]}_seq{inputshape[1]}'
    model_save_path.mkdir(parents=True, exist_ok=True)
    return model_save_path

if __name__ =='__main__':
    opt = parser_args()
    is_cover = TEST_GOLDEN is not None and TEST_GOLDEN.isdigit() and TEST_GOLDEN == '1'

    num_loop = 100
    torch_model = get_torch_model(opt.torch_model_path)
    lyngor_model = get_lyngor_model(opt.lyngor_model_path, not is_cover)

    model_name = str(Path(opt.lyngor_model_path).parents[0].stem)
    build_version = str(Path(opt.lyngor_model_path).parents[1]).split('/')[-1]

    # 用于对比测试单张实际图片时编译生成物和原始框架输出差异
    if is_cover:
        arch = Path(opt.torch_model_path).stem
        is_quant = 'quant' in model_name
        inputshape = [opt.batch_size, opt.max_seq_length]
        save_path = generator_save_name(arch, inputshape=inputshape)
        mse_diff = model_compare_image(lyngor_model, torch_model, opt.input, name=save_path, build_version=build_version, inputshape=inputshape, is_quant=is_quant, max_token_index=opt.max_token_index)

    # 用于对比测试随机数输入时编译生成物和原始框架输出差异
    else:
        mse_diff = model_compare(
            lyngor_model=lyngor_model,
            torch_model=torch_model,
            num_loop=num_loop,
            batch_size=opt.batch_size,
            seq_length=opt.max_seq_length,
            max_token_index=opt.max_token_index,
            )

    print('{} compare with framework, mse loss: {}'.format(model_name, mse_diff))
      