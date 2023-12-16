import torch
import argparse
from pathlib import Path
import lyngor
import sys
lyngor.bert_to_cpu = True
lyngor.op_graph_batch_limit = 28
from transformers import BertModel 

FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from lynxi_model_compile import build_model


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model.pt path(s)')
    parser.add_argument('--quant', action='store_true', help='INT8 quantization')
    parser.add_argument('--target', type=str, default='apu', choices=["apu","arm"], help='buiding method')
    parser.add_argument('--output_path', type=str, default=None, help='output path')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--max_seq_length', type=int, default=128, help='The max length of input sequence!')
    parser.add_argument("--input_type", dest="input_type", type=str, default="int16", choices=["int16","float16",], help="设置输入数据类型set inputs nodes data type")
    parser.add_argument("--output_type", dest="output_type", type=str, default="float16", choices=["int8","uint8","float16","float32"], help="设置输出类型set output nodes data type")

    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parse_opt()
    print(opt)

    ### 生成物路径
    model_name = Path(opt.model).stem

    ### 生成物路径
    save_root = f"runtime/Lyngor_{lyngor.version}_{lyngor.build_version}"
    Path(save_root).mkdir(parents=True, exist_ok=True)

    # 编译生成物的存储路径
    out_path = save_root + f"/{model_name}_{opt.target}_b{opt.batch_size}_sl{opt.max_seq_length}_c3_i{opt.input_type}_o{opt.output_type}_0000"
    if opt.output_path is None:
        opt.output_path = out_path
    
    input_shape = [opt.batch_size, opt.max_seq_length]
    input_dict = {'input_ids': [input_shape, 'long'],
                  'attention_mask': [input_shape, 'long'],
                  'token_type_ids': [input_shape, 'long']}
    
    model = BertModel.from_pretrained(opt.model)
    model.config.return_dict = False
    model.eval()

    build_model(
        model,
        model_type='Pytorch',
        input_nodes=None,
        output_nodes=None,
        imgsz=None,
        input_type=opt.input_type,
        output_type=opt.output_type,
        mean=0,
        variance=1,
        batch_size=opt.batch_size,
        transpose_axis=[()],
        out_transpose_axis=[()],
        opt_level=3,
        post_mode=0,
        output_path=opt.output_path,
        quant=opt.quant,
        inputs_dict=input_dict,
        run_batch=1,
        version=0,
    )
