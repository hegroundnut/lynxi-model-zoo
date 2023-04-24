import lynpy
import numpy as np
import onnxruntime
import cv2
import torch

# lynxi py-sdk推理接口封装
class lynxiInfer(object):
    def __init__(self, model_path, deviceId=0, cover_type=True) -> None:
        self.engine = lynpy.Model(path=model_path, dev_id=deviceId)
        self.cover_type = cover_type
    
    def run(self, x):
        input = self.engine.input_tensor().from_numpy(x).apu()
        self.engine(input).cpu()
        outputs = []
        for out in self.engine.output_list()[0]:
            if self.cover_type:
                outputs.append(out.cpu().numpy().astype(np.float32))
            else:
                outputs.append(out.cpu().numpy())
        return outputs

    def __call__(self, x):
        return self.run(x)

# onnxruntime推理接口封装
class onnxInfer(object):
    def __init__(self, model_path) -> None:
        self.seesion = onnxruntime.InferenceSession(model_path)
        self.input = self.seesion.get_inputs()
        self.output_names = []
        outputs = self.seesion.get_outputs()
        self.input_name = self.input[0].name
        for i in range(len(self.seesion.get_outputs())):
            self.output_names.append(self.seesion.get_outputs()[i].name)

    def getInputShape(self) -> list:
        return self.input[0].shape

    def getOutputNames(self) -> list:
        return self.output_names

    # 暂时仅支持单输入，多输入后期再支持，且输入需要在调用前完成预处理
    def run(self, x):
        pred = self.seesion.run(self.output_names, {self.input_name: x})
        return pred

    def __call__(self, x):
        return self.run(x)

# opencv-dnn实现darknet推理封装，暂时仅测试了yolov2以及yolov3
class DarknetInfer(object):
    def __init__(self, model_cfg, model_weights) -> None:
        self.net = cv2.dnn.readNetFromDarknet(
            cfgFile=model_cfg,
            darknetModel=model_weights
        )

        output_names = self.net.getUnconnectedOutLayersNames()
        new_output_names = []
        for out_name in output_names:
            out_idx = self.net.getLayerId(out_name)
            layer = self.net.getLayer(out_idx)
            # 若为yolo层则取yolo层之前的作为输出
            if layer.type == 'Region':
                new_output_names.append(self.net.getLayer(out_idx - 2).name)
            else:
                new_output_names.append(layer.name)

        self.output_names = new_output_names

    def run(self, input_datas):
        # 输入应该是归一化并且resize好的数据，数据排布为CHW
        if (len(input_datas.shape) == 3):
            input_datas = input_datas[None]
        self.net.setInput(input_datas)

        outputs = self.net.forward(self.output_names)
        return outputs

    def __call__(self, input_datas):
        return self.run(input_datas)


# 为了避免编译caffe，采用cv2.dnn来推理caffe模型
class CaffeInfer(object):
    def __init__(self, prototxt, caffemodel, mean=[0.0], std=[1.0], output_names=None) -> None:
        self.net = cv2.dnn.readNetFromCaffe(prototxt=prototxt, caffeModel=caffemodel)

        self.output_names = self.net.getUnconnectedOutLayersNames()
        self.mean = mean
        self.std = std

    def run(self, input_datas):
        # 输入应该是归一化并且resize好的数据，数据排布为NCHW
        self.net.setInput(input_datas)

        outputs = self.net.forward(self.output_names)
        return outputs

    def __call__(self, input_datas):
        return self.run(input_datas)

class torchInfer(object):
    def __init__(self, model_path='') -> None:
        if 'torchscript' in model_path:
            self.model = torch.jit.load(model_path)
        elif 'pt' in model_path or 'pth' in model_path:
            self.model = torch.load(model_path)
        else:
            raise 'model type error'
        
    @torch.no_grad()
    def run(self, data):
        # 输入可以是np.ndarray或者torch.Tensor，需要归一化好，且reshape成模型输入形式
        input = None
        if isinstance(data, np.ndarray):
            input = torch.from_numpy(data)
        elif isinstance(data, torch.Tensor):
            input = data

        out = self.model(input)
        if not isinstance(out, (list, tuple)):
            return [out.numpy()]
        else:
            output = [x.numpy() for x in out]
            return output

    @torch.no_grad()
    def __call__(self, data):
        return self.run(data)