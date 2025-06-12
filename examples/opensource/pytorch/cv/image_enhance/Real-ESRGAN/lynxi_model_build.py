import argparse
import os
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
CODE_ROOT = FILE.parent / 'Real-ESRGAN'
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))  # add CODE_ROOT to PATH

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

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

from lynxi_model_compile import build_model

import lyngor as lyn
import pass_function

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model.pt path(s)')
    parser.add_argument('--model_type', type=str, default='Pytorch', help='framework name')
    parser.add_argument("--input_type", dest="input_type", type=str, default="uint8", choices=["int8","uint8","float16","float32"], help="设置输入数据类型set inputs nodes data type")
    parser.add_argument("--input_nodes", dest="input_nodes", nargs='+',type=str, default=['input'], help="设置输入节点set input nodes")
    parser.add_argument("--transpose_axis", dest="transpose_axis", nargs='+',type=str, default=[(0,3,1,2)], help="设置输出转置轴set input transpose axis")
    parser.add_argument("--out_transpose_axis", dest="out_transpose_axis", nargs='+',type=str, default=[()], help="设置输出转置轴set output transpose axis")
    parser.add_argument("--output_nodes", dest="output_nodes", nargs='+',type=str, default=None, help="设置输出节点set output nodes")
    parser.add_argument("--output_type", dest="output_type", type=str, default="float16", choices=["int8","uint8","float16","float32"], help="设置输出类型set output nodes data type")
    parser.add_argument('--imgsz', nargs='+', type=int, default=[256, 256], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[255.0], help='norm std')
    parser.add_argument('--output_path', type=str, default=None, help='output path')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--build_mode', type=str, default='abc_only', help='apu build mode')
    parser.add_argument('--opt_level', type=int, default=3, help='optimization level')
    parser.add_argument('--post_mode', type=int, default=0, help='set yolov5 post model type')
    parser.add_argument('--quant', action='store_true', help='INT8 quantization')
    parser.add_argument('--quant_images', type=str, default='../../../../../../dataset/ilsvrc2012/image/', help='quant images dir')
    parser.add_argument('--quant_wscale', type=str, default='max_c', help='quant wscale. "power2" : 取比最大值大的2^n作为scale ; "max" : 取最大值作为scale; "max_c" : 逐通道取最大值作为scale')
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
    out_path = save_root + f"/{model_name}_b{opt.batch_size}_h{opt.imgsz[0]}_w{opt.imgsz[1]}_c1_i{opt.input_type}_o{opt.output_type}_0000"

    if opt.output_path is None:
        opt.output_path = out_path

    print(opt.output_path)
    custom_opt = {
        'singlegraph_after': [
            pass_function.YoloSplit(),
            pass_function.YoloSplit_add(),],
    }

    # Load model
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
    model.load_state_dict(torch.load(opt.model, map_location=torch.device('cpu'))["params_ema"], strict=True) 
    model.eval()

    build_model(
        model,
        model_type=opt.model_type,
        input_nodes=opt.input_nodes,
        output_nodes=opt.output_nodes,
        imgsz=opt.imgsz,
        input_type=opt.input_type,
        output_type=opt.output_type,
        mean=opt.mean,
        variance=opt.variance,
        batch_size=opt.batch_size,
        transpose_axis=opt.transpose_axis,
        out_transpose_axis=opt.out_transpose_axis,
        build_mode=opt.build_mode,
        opt_level=opt.opt_level,
        post_mode=opt.post_mode,
        output_path=opt.output_path,
        quant=opt.quant,
        quant_images=opt.quant_images,
        quant_wscale=opt.quant_wscale,
        run_batch=opt.batch_size,
        custom_opt=custom_opt,
    )