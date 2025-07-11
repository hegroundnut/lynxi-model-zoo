import lyngor as lyn
import argparse
import os
import numpy as np

from pathlib import Path

os.environ["DMLC_LOG_DEBUG"] = "0" # DEBUG日志标志 0关 1开

# 解决部分模型因为不同版本torch导致api不兼容问题
def remove_upsample_api(model_type, model):
    import torch
    if model_type.lower() == "pytorch" and isinstance(model, torch.nn.Module):
        for m in model.modules():
            if type(m) is torch.nn.Upsample and not hasattr(m, "recompute_scale_factor"):
                print("remove recompute_scale_factor done")
                m.recompute_scale_factor = None  # torch 1.11.0 compatility
    return model

# 定义模型编译函数
def build_model(
        model,
        model_type="Caffe",
        weight="",
        input_nodes=None,
        output_nodes=None,
        imgsz=[224, 224],
        input_type="uint8",
        output_type="float16",
        mean=[0.0],
        variance=[1.0],
        batch_size=1,
        transpose_axis=[(0,3,1,2)],
        out_transpose_axis=[()],
        build_mode="abc_only",
        opt_level=4,
        post_mode=0,
        output_path=None,
        quant=False,
        quant_images="",
        quant_wscale="max_c",
        **kwargs,
        ):
    
    inputs_dict = None
    if "inputs_dict" in kwargs.keys():
        inputs_dict = kwargs["inputs_dict"]
        kwargs.pop("inputs_dict")
    if inputs_dict is None:
        input_shapes = None
        if len(imgsz) == 2:
            input_shapes = [1, 3, imgsz[0], imgsz[1]]
        else:
            input_shapes = [1, 3, imgsz[0], imgsz[0]]
        inputs_dict = {input_nodes[0] : [input_shapes, "float32"]}
    ### 量化校准相关
    ### 检查文件夹里是否有图片, 生成校验数据集
    qconf=None
    use_kwargs_qconf = False
    if "qconf" in kwargs.keys():
        qconf = kwargs["qconf"]
        use_kwargs_qconf = qconf is not None
        kwargs.pop("qconf")
    if quant and qconf is None:
        dataset = []
        jpgs = []
        for root, dirs, files in os.walk(quant_images):
            for f in files:
                jpgs.append(os.path.join(root,f))
        # print("jpgs:", jpgs)

        # 仅对于单输入有效
        input_shapes = inputs_dict[input_nodes[0]][0]
        import cv2
        for fname in jpgs:
            image = cv2.imread(fname)
            resize_image = cv2.resize(image, (input_shapes[3],input_shapes[2]))
            color_image = cv2.cvtColor(resize_image, cv2.COLOR_BGR2RGB)
            tempdata = np.expand_dims(color_image, axis=0).astype(input_type)
            dataset.append({input_nodes[0]:tempdata})
        ### 生成qconf参数
        qconf = lyn.qconf(dataset, wscale=quant_wscale)

    remove_upsample_api(model_type=model_type, model=model)

    # 步骤a：使用lyn.DLModel将模型转换为算子图
    mod = lyn.DLModel()
    mod.load(
        model=model,
        model_type=model_type,
        weight=weight,
        inputs_dict=inputs_dict,
        outputs=output_nodes,
        mean=mean,
        variance=variance,
        in_type=input_type,
        out_type=output_type,
        transpose_axis=transpose_axis,
        out_transpose_axis=out_transpose_axis,) 
    # 步骤b：通过lyn.Builder对算子图进行编译，得到推理引擎（既新模型）
    offline_builder = lyn.Builder(target='apu')
    if quant:
        offline_builder.build(mod.graph, mod.params, out_path=output_path, build_mode=build_mode, opt_level=opt_level, post_mode=post_mode, qconf=qconf, **kwargs)
    else:
        offline_builder.build(mod.graph, mod.params, out_path=output_path, build_mode=build_mode, post_mode=post_mode, opt_level=opt_level, **kwargs)
    print("###[lynbuild] model build end! output_path is:", output_path)
    return output_path

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model.pt path(s)')
    parser.add_argument('--weight', type=str, default='', help='caffemodel')
    parser.add_argument('--model_type', type=str, default='Caffe', help='framework name')
    parser.add_argument("--input_type", dest="input_type", type=str, default="uint8", choices=["int8","uint8","float16","float32"], help="设置输入数据类型set inputs nodes data type")
    parser.add_argument("--input_nodes", dest="input_nodes", nargs='+',type=str, default=['data'], help="设置输入节点set input nodes")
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
    parser.add_argument('--post_mode', type=int, default=0, help='set yolov5 post model type')
    parser.add_argument('--quant', action='store_true', help='INT8 quantization')
    parser.add_argument('--quant_images', type=str, default='../../../../../../dataset/ilsvrc2012/image/', help='quant images dir')
    parser.add_argument('--quant_wscale', type=str, default='max_c', help='quant wscale. "power2" : 取比最大值大的2^n作为scale ; "max" : 取最大值作为scale; "max_c" : 逐通道取最大值作为scale')
    opt = parser.parse_args()
    return opt

if __name__ == "__main__":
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
        out_path+="_quant"

    if opt.output_path is None:
        opt.output_path = out_path

    print(opt.output_path)

    print(opt.mean)
    print(opt.variance)

    build_model(
        opt.model,
        model_type=opt.model_type,
        weight=opt.weight,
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
    )

    print("model build done")
