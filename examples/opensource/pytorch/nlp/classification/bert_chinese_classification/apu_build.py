import torch
import lyngor as lyn
import argparse
from pathlib import Path
lyn.bert_to_cpu=True
lyn.op_graph_batch_limit = 28

def buile_model(
        model_path,
        batch_size=1,
        max_seq_length=128,
        quant=False,
        out_path=None,
        in_type='int16',
        out_type='float16',
        target='apu',
):
    if quant:
        print('Can not support quant now!')
        return

    input_shape = [batch_size, max_seq_length]
    input_dict = {'input_ids': [input_shape, 'long'],
                  'attention_mask': [input_shape, 'long'],
                  'token_type_ids': [input_shape, 'long']}


    DLModelLoader = lyn.DLModel()
    print("Start DLModel.load.")

    DLModelLoader.load(
        model_path, 
        model_type='Pytorch',
        inputs_dict=input_dict, 
        in_type=in_type,
        out_type=out_type,
        )

    DLModelBuilder = lyn.Builder(target=target, is_map=True)
    DLModelBuilder.build(mod=DLModelLoader.graph, params=DLModelLoader.param, out_path=out_path, version=1)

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
    save_root = f"runtime/Lyngor_{lyn.version}_{lyn.build_version}"
    Path(save_root).mkdir(parents=True, exist_ok=True)

    # 编译生成物的存储路径
    out_path = save_root + f"/{model_name}_{opt.target}_b{opt.batch_size}_sl{opt.max_seq_length}_c3_i{opt.input_type}_o{opt.output_type}_0000"
    if opt.output_path is None:
        opt.output_path = out_path

    buile_model(
        model_path=opt.model,
        out_path=opt.output_path,
        batch_size=opt.batch_size,
        max_seq_length=opt.max_seq_length,
        quant=opt.quant,
        in_type=opt.input_type,
        out_type=opt.output_type,
        target=opt.target,
    )
