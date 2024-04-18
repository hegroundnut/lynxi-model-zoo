import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'OpenVINO-YOLOV4/'  # YOLOv4 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

import tensorflow as tf
import yolo_v4
import yolo_v4_tiny
from utils import load_weights, load_coco_names, detections_boxes, freeze_graph

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from lynxi_model_compile import build_model

import lyngor as lyn
os.environ["DMLC_LOG_DEBUG"] = "0" # DEBUG日志标志 0关 1开

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model.pt path(s)')
    parser.add_argument('--model_type', type=str, default='Tensorflow', help='framework name')
    parser.add_argument("--input_type", dest="input_type", type=str, default="uint8", choices=["int8","uint8","float16","float32"], help="设置输入数据类型set inputs nodes data type")
    parser.add_argument("--input_nodes", dest="input_nodes", nargs='+',type=str, default=['inputs'], help="设置输入节点set input nodes")
    parser.add_argument("--transpose_axis", dest="transpose_axis", nargs='+',type=str, default=[()], help="设置输出转置轴set input transpose axis")
    parser.add_argument("--out_transpose_axis", dest="out_transpose_axis", nargs='+',type=str, default=[()], help="设置输出转置轴set output transpose axis")
    parser.add_argument("--output_nodes", dest="output_nodes", nargs='+',type=str, default=None, help="设置输出节点set output nodes")
    parser.add_argument("--output_type", dest="output_type", type=str, default="float16", choices=["int8","uint8","float16","float32"], help="设置输出类型set output nodes data type")
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640, 640], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--arch', type=str, default=None, help='model arch')
    parser.add_argument('--output_path', type=str, default=None, help='output path')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--build_mode', type=str, default='abc_only', help='apu build mode')
    parser.add_argument('--opt_level', type=int, default=3, help='optimization level')
    parser.add_argument('--post_mode', default=0, type=int, help='post mode')
    parser.add_argument('--quant', action='store_true', help='INT8 quantization')
    parser.add_argument('--quant_images', type=str, default='../../../../../../dataset/ilsvrc2012/image/', help='quant images dir')
    parser.add_argument('--quant_wscale', type=str, default='max_c', help='quant wscale. "power2" : 取比最大值大的2^n作为scale ; "max" : 取最大值作为scale; "max_c" : 逐通道取最大值作为scale')
    opt = parser.parse_args()

    return opt



def load_model(cfg, imgsz, modelpath, outputpath):

    class_names = "./OpenVINO-YOLOV4/cfg/coco.names"
    if 'tiny' in cfg:
        model = yolo_v4_tiny.yolo_v4_tiny
    else:
        model = yolo_v4.yolo_v4

    classes = load_coco_names(class_names)

    # placeholder for detector inputs
    inputs = tf.placeholder(tf.float32, [None, imgsz[0], imgsz[1], 3], "inputs")

    with tf.variable_scope('detector'):
        detections = model(inputs, len(classes), data_format='NHWC')
        load_ops = load_weights(tf.global_variables(scope='detector'), modelpath)
    # Sets the output nodes in the current session
    boxes = detections_boxes(detections)

    with tf.Session() as sess:
        sess.run(load_ops)
        freeze_graph(sess, outputpath)

def get_qconf(quant_images, input_shapes, input_node, quant_wscale, input_type='uint8'):
    dataset = []
    jpgs = []
    for root, dirs, files in os.walk(quant_images):
        for f in files:
            jpgs.append(os.path.join(root,f))
    # print("jpgs:", jpgs)

    import cv2
    for fname in jpgs:
        image = cv2.imread(fname)
        resize_image = cv2.resize(image, (input_shapes[1],input_shapes[2]))
        color_image = cv2.cvtColor(resize_image, cv2.COLOR_BGR2RGB)
        tempdata = np.expand_dims(color_image, axis=0).astype(input_type)
        dataset.append({input_node:tempdata})
    ### 生成qconf参数
    qconf = lyn.qconf(dataset, wscale=quant_wscale)
    return qconf

if __name__ == '__main__':
    opt = parse_opt()
    print(opt)

    ### 生成物路径
    model_name = Path(opt.model).stem

    cfg = f'./OpenVINO-YOLOV4/cfg/{model_name}.cfg' if model_name == 'yolov4' else opt.model.replace('.weights', '.cfg')
    save_model = opt.model.replace('.weights', '.pb')
    load_model(cfg, opt.imgsz, opt.model, save_model)

    opt.model = save_model

    ### 生成物路径
    save_root = f"runtime/Lyngor_{lyn.version}_{lyn.build_version}"
    Path(save_root).mkdir(parents=True, exist_ok=True)

    # 编译生成物的存储路径
    out_path = save_root + f"/{opt.arch}_{opt.model_type.lower()}_b{opt.batch_size}_h{opt.imgsz[0]}_w{opt.imgsz[1]}_c3_i{opt.input_type}_o{opt.output_type}_0000"

    if opt.post_mode == 1:
        out_path += "_x7"

    if opt.quant:
        out_path += "_quant"

    if opt.output_path is None:
        opt.output_path = out_path

    inputs_dict = {"inputs": [1, opt.imgsz[0], opt.imgsz[1], 3]}
    print(opt.output_path)
    qconf = None
    if opt.quant:
        qconf = get_qconf(opt.quant_images, inputs_dict["inputs"], "inputs", opt.quant_wscale, opt.input_type)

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
        inputs_dict=inputs_dict,
        qconf=qconf,
        run_batch=opt.batch_size,
    )
