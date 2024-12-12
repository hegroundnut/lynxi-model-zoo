import argparse
import os
import sys
import lyngor as lyn
from pathlib import Path
import torch

FILE = Path(__file__).resolve()

CODE_ROOT = FILE.parent / 'AlphaPose'
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))  # add CODE_ROOT to PATH

from alphapose.models.fastpose import FastPose
from alphapose.models import builder
from alphapose.utils.config import update_config

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from lynxi_model_compile import build_model
# os.environ['DMLC_LOG_DEBUG']='1'

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model name')
    parser.add_argument('--model_type', type=str, default='ONNX', help='framework name')
    parser.add_argument("--input_type", dest="input_type", type=str, default="uint8", choices=["int8","uint8","float16","float32"], help="设置输入数据类型set inputs nodes data type")
    parser.add_argument("--input_nodes", dest="input_nodes", nargs='+',type=str, default=['input'], help="设置输入节点set input nodes")
    parser.add_argument("--transpose_axis", dest="transpose_axis", nargs='+',type=str, default=[(0,3,1,2)], help="设置输出转置轴set input transpose axis")
    parser.add_argument("--output_type", dest="output_type", type=str, default="float16", choices=["int8","uint8","float16","float32"], help="设置输出类型set output nodes data type")
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640, 640], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--output_path', type=str, default=None, help='output path')
    parser.add_argument('--opt_level', type=int, default=3, help='optimization level')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--build_mode', type=str, default='abc_only', help='apu build mode')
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
    save_root = f"runtime/Lyngor_{lyn.version}_{lyn.build_version}"
    Path(save_root).mkdir(parents=True, exist_ok=True)

    # 编译生成物的存储路径
    out_path = save_root + f"/{model_name}_b{opt.batch_size}_h{opt.imgsz[0]}_w{opt.imgsz[1]}_c3_i{opt.input_type}_o{opt.output_type}_0000"

    if opt.quant:
        out_path += "_quant"

    if opt.output_path is None:
        opt.output_path = out_path

    if '.onnx' not in opt.model:
        cfg = update_config(str(CODE_ROOT / "configs/halpe_26/resnet/256x192_res50_lr1e-3_1x.yaml"))

        pose_model = builder.build_sppe(cfg.MODEL, preset_cfg=cfg.DATA_PRESET)
        pose_model.load_state_dict(torch.load(opt.model, map_location=torch.device('cpu')))
        pose_model.eval()
        onnx_model_path = opt.model.replace('pth', 'onnx')
        tmp_in = torch.zeros(1, 3, opt.imgsz[0], opt.imgsz[1])
        torch.onnx.export(pose_model, tmp_in, onnx_model_path, verbose=False, input_names=['input'], output_names=['out'], opset_version=12)

    # norm:
    # rgb format
    # y = (x / 255) - [0.406, 0.457, 0.480]

    build_model(
        onnx_model_path,
        weight=None,
        model_type=opt.model_type,
        input_nodes=opt.input_nodes,
        imgsz=opt.imgsz,
        input_type=opt.input_type,
        output_type=opt.output_type,
        mean=opt.mean,
        variance=opt.variance,
        batch_size=opt.batch_size,
        transpose_axis=opt.transpose_axis,
        output_path=opt.output_path,
        build_mode=opt.build_mode,
        quant=opt.quant,
        opt_level=opt.opt_level,
        quant_images=opt.quant_images,
        quant_wscale=opt.quant_wscale,
        run_batch=opt.batch_size,
    )