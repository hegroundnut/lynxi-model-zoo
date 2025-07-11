import argparse
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision.models.resnet import *
from torch.nn import functional as F

FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from lynxi_model_compile import build_model

import lyngor as lyn

class resnet_softmax(nn.Module):
    def __init__(self, model_path=None, arch='resnet50') -> None:
        super().__init__()
        if model_path is None:
            # load model from url
            self.net = eval(arch)(pretrained=True)

        else:
            # load model from local
            self.net = eval(arch)()
            self.net.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

        self.net.eval()

    def forward(self, x):
        x = self.net(x)
        x = F.softmax(x, dim=1)
        return x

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
    parser.add_argument('--imgsz', nargs='+', type=int, default=[224, 224], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--output_path', type=str, default=None, help='output path')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--build_mode', type=str, default='abc_only', help='apu build mode')
    parser.add_argument('--opt_level', type=int, default=3, help='optimization level')
    parser.add_argument('--arch', type=str, default='resnet50', help='model arch')
    parser.add_argument('--post_mode', type=int, default=0, help='set yolov5 post model type')
    parser.add_argument('--core_mem_mode', type=str, default='auto', help='图切分策略')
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
    out_path = save_root + f"/{model_name}_b{opt.batch_size}_h{opt.imgsz[0]}_w{opt.imgsz[1]}_c3_i{opt.input_type}_o{opt.output_type}_0000"

    if opt.quant:
        out_path += "_quant"

    if opt.output_path is None:
        opt.output_path = out_path

    print(opt.output_path)
    inputs_dict=None
    qconf=None
    num_cores=0

    # 单batch非量化采用24核模式
    if opt.batch_size==1 and opt.quant==False:
        opt.core_mem_mode='unifycache'
        opt.post_mode=700
        
    elif opt.batch_size in [8, 16]:
        lyn.op_graph_batch_limit = opt.batch_size       # 卷积op图batch维支持上线，高于此数值则切batch维
        lyn.auto_slice_threshold = 3000000      # 自动切分算子上限
        if opt.arch in ['resnet50', 'resnet101']:
            num_cores=28        # 此两种模型适合28batch
        
        # 采用-b实现多batch，底层可能更改实际支持batch数，此处选择直接在输入形状强制实现目标batch
        input_shapes = [opt.batch_size, 3, opt.imgsz[0], opt.imgsz[1]]
        inputs_dict = {opt.input_nodes[0]:input_shapes}
        
        dataset = []
        jpgs = []
        imag_batch = []
        for root, dirs, files in os.walk(opt.quant_images):
            for f in files:
                jpgs.append(os.path.join(root,f))
                
        if opt.quant:
            import cv2
            import numpy as np
            for fname in jpgs:
                image = cv2.imread(fname)
                resize_image = cv2.resize(image, (opt.imgsz[0],opt.imgsz[1]))
                color_image = cv2.cvtColor(resize_image, cv2.COLOR_BGR2RGB)
                imag_batch.append(color_image.astype(opt.input_type))
                if len(imag_batch) == opt.batch_size:
                    tempdata = np.stack(imag_batch, axis=0)
                    dataset.append({opt.input_nodes[0]:tempdata})
                    tempdata=[]
            ### 生成qconf参数
            qconf = lyn.qconf(dataset, wscale=opt.quant_wscale)
        opt.batch_size=1

    # Load model
    model = resnet_softmax(opt.model, opt.arch)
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
        core_mem_mode=opt.core_mem_mode,
        inputs_dict=inputs_dict,
        qconf=qconf,
        num_cores=num_cores,
    )