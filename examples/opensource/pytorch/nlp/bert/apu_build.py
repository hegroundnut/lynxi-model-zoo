import torch
import argparse
from pathlib import Path
import lyngor
import sys
<<<<<<< HEAD
lyngor.bert_to_cpu = True
lyngor.op_graph_batch_limit = 28
from transformers import BertModel 
=======
# lyngor.bert_to_cpu = True
lyngor.use_batch_add = True
lyngor.op_graph_batch_limit = 28
from transformers import BertModel

import sys
import pkg_resources
# 判断python版本是否大于等于3.10并且transformers版本小于等于4.37.0
if sys.version_info >= (3, 10) and pkg_resources.get_distribution("transformers").version > "4.37.0":
    print("[Error]: transformers version greater than 4.37.0 not support for Bert Model, pls use transformers v4.37.0")
    sys.exit(1)
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd

FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from lynxi_model_compile import build_model
<<<<<<< HEAD
=======
import pass_function

singlegraph_after = [
                pass_function.addtosubtract(),
                pass_function.BertAttentionSplit(),
                pass_function.FoldConstant(),
                pass_function.Bertchange(),
                pass_function.YOLOVOpRemover(),
                pass_function.BertReduceOperation(),
                # pass_function.ExpToFit(),
                pass_function.DivideToLut(),
                pass_function.RemoveUnusedOp(),
                pass_function.ReshapeMoveAndDel(),
                pass_function.SpeechTrans(),
                # pass_function.MulToConv(),
                pass_function.FoldConstant(),
                pass_function.EliminateCommonSubexpr(),
            ]
quantize_after = [
                pass_function.topkdivide(),
                pass_function.gelutolut()
            ]
splitgraph_before = [
                pass_function.Softmaxreplace(),
                pass_function.Bertop2input(),
                # pass_function.Bertoptocpu2(),
                pass_function.Takeoptoapu(),
            ]

singlegraph_before = [
                pass_function.Softmaxreplace(),
            ]

custom_opt_bert = {
                'quantize_after': quantize_after,
                'splitgraph_before': splitgraph_before,
                'singlegraph_after': singlegraph_after,
                'singlegraph_before': singlegraph_before,
            }

>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd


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

<<<<<<< HEAD
=======

def check_lyngor_version(version, build_version):
    cur_ver = '.'.join(lyngor.version.split('.')[:2])  # 1.1*
    cur_build = lyngor.build_version.replace('-', '')[:8]  # 202407241043 or 2024-07-24-10-43-22
    return cur_ver >= version and cur_build >= build_version


>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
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
<<<<<<< HEAD
    
=======

>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
    input_shape = [opt.batch_size, opt.max_seq_length]
    input_dict = {'input_ids': [input_shape, 'long'],
                  'attention_mask': [input_shape, 'long'],
                  'token_type_ids': [input_shape, 'long']}
<<<<<<< HEAD
    
=======

>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
    model = BertModel.from_pretrained(opt.model)
    model.config.return_dict = False
    model.eval()

<<<<<<< HEAD
=======
    post_mode = 0
    version = 0
    core_slice = True
    if check_lyngor_version('1.18', '20240618'):
        post_mode = 47
        version = 1
        core_slice = False

>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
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
<<<<<<< HEAD
        post_mode=0,
=======
        post_mode=post_mode,
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
        output_path=opt.output_path,
        quant=opt.quant,
        inputs_dict=input_dict,
        run_batch=1,
<<<<<<< HEAD
        version=0,
=======
        version=version,
        core_slice=core_slice,
        custom_opt=custom_opt_bert,
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
    )
