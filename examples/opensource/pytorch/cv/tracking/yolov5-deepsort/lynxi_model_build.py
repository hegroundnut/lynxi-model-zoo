from pathlib import Path
import sys, os
import torch

import argparse

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
print(ROOT)
if str(ROOT / 'Yolov5_StrongSORT_OSNet') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet'))  # add ROOT to PATH
if str(ROOT / 'Yolov5_StrongSORT_OSNet/yolov5') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/yolov5'))  # add yolov5 ROOT to PATH
if str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort'))  # add strong_sort ROOT to PATH
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort/deep/reid'))  # add strong_sort/deep/reid ROOT to PATH

if str(ROOT.parents[5] / 'python') not in sys.path:
    sys.path.append(str(ROOT.parents[5] / 'python'))
ROOT = Path(os.path.relpath(ROOT / 'Yolov5_StrongSORT_OSNet', Path.cwd()))  # relative

from strong_sort.deep.reid_model_factory import show_downloadeable_models, get_model_url, get_model_name
from strong_sort.deep.reid.torchreid.utils import check_isfile, load_pretrained_weights, compute_model_complexity
from strong_sort.deep.reid.torchreid.utils.tools import download_url
from strong_sort.deep.reid.torchreid.models import build_model as deep_sort_build_model

from lynxi_model_compile import build_model

import lyngor as lyn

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
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640, 640], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--output_path', type=str, default=None, help='output path')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--build_mode', type=str, default='abc_only', help='apu build mode')
    parser.add_argument('--opt_level', type=int, default=4, help='optimization level')
    parser.add_argument('--post_mode', type=int, default=0, help='set yolov5 post model type')
    parser.add_argument('--quant', action='store_true', help='INT8 quantization')
    parser.add_argument('--quant_images', type=str, default='../../../../../../dataset/ilsvrc2012/image/', help='quant images dir')
    parser.add_argument('--quant_wscale', type=str, default='max_c', help='quant wscale. "power2" : 取比最大值大的2^n作为scale ; "max" : 取最大值作为scale; "max_c" : 逐通道取最大值作为scale')
    opt = parser.parse_args()

    return opt

def load_model(weight):
    model_name = get_model_name(weight)
    model = deep_sort_build_model(
        model_name,
        num_classes=1,
        pretrained=False,
        use_gpu=False,
    )

    load_pretrained_weights(model, weight)

    return model

if __name__ == '__main__':
    opt = parse_opt()
    print(opt)

    ### 生成物路径
    model_name = Path(opt.model).stem

    ### 生成物路径
    save_root = f"runtime/Lyngor_{lyn.version}_{lyn.build_version}"
    Path(save_root).mkdir(parents=True, exist_ok=True)

    # 编译生成物的存储路径
    out_path = save_root + f"/{model_name}_b{opt.batch_size}_h{opt.imgsz[0]}_w{opt.imgsz[1]}_c3_i{opt.input_type}_o{opt.output_type}_0000"

    if opt.quant:
        out_path += "_quant"

    if opt.output_path is None:
        opt.output_path = out_path

    print(opt.output_path)

    # Load model
    model = load_model(Path(opt.model))

    model.eval()

    # save torchscript model
    save_name = opt.model.replace('pt', 'torchscript')
    # torchscript模型未保存时保存一次
    if not Path(save_name).exists():
        input = torch.ones(1, 3, opt.imgsz[0], opt.imgsz[1])
        trace = torch.jit.trace(model, input, strict=False)
        trace.save(save_name)

    opt.model = model

    build_model(
        opt.model,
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
    )