import lynpy
import numpy as np
import onnxruntime
import cv2
import torch

def pad_to_batch(input, run_batch):
    valid_batch = input.shape[0]
    if isinstance(input, torch.Tensor):
        # 输入数据batch和模型编译batch一致
        if valid_batch == run_batch:
            return input.detach().cpu().numpy(), valid_batch
        # 输入数据少于模型编译batch，需要pad数据
        if valid_batch < run_batch:
            batch_in = torch.zeros(run_batch, *input.shape[1:], dtype=input.dtype, device=input.device)
            batch_in[:valid_batch] = input
            return batch_in.detach().cpu().numpy(), valid_batch
    elif isinstance(input, np.ndarray):
        # 输入数据batch和模型编译batch一致
        if valid_batch == run_batch:
            return input, valid_batch
        # 输入数据少于模型编译batch，需要pad数据
        if valid_batch < run_batch:
            batch_in = np.zeros((run_batch, *input.shape[1:]), dtype=input.dtype)
            batch_in[:valid_batch] = input
            return batch_in, valid_batch

# lynxi py-sdk推理接口封装
class lynxiInfer(object):
    def __init__(self, model_path, deviceId=0, cover_type=True) -> None:
        self.engine = lynpy.Model(path=model_path, dev_id=deviceId)
        self.cover_type = cover_type
        self.batch_size = self.engine.batch_size
        self.inputs_type = self.engine.get_input_dtype()
        self.num_inputs = len(self.inputs_type)

    """
        apu推理之后输出
        [batch0][tensor0, tensor1, ..., tensorX]
        [batch1][tensor0, tensor1, ..., tensorX]
        ...
        [batchN][tensor0, tensor1, ..., tensorX]

        将其转变为
        [batch_tensor0, batch_tensor1, batch_tensor2, ...]
    """
    def output_list(self, input):
        self.engine(input)
        apu_outs_list = self.engine.output_list()
        outputs = []

        num_nodes = len(apu_outs_list[0])
        out_tensors = [[] for _ in range(num_nodes)]

        for batch_outputs in apu_outs_list:   # 遍历batch
            for n, node in enumerate(batch_outputs):    # 遍历输出节点
                if self.cover_type:
                    out_tensors[n].append(node.cpu().numpy().astype(np.float32))
                else:
                    out_tensors[n].append(node.cpu().numpy())

        outputs = [np.concatenate(out_tensors[n]) for n in range(num_nodes)]
        return outputs
                
    def run(self, x):
        # 输入为单节点
        input = None
        if isinstance(x, np.ndarray):
            input = self.engine.input_tensor().from_numpy(x).apu()
        elif isinstance(x, list) and self.num_inputs != 1:      # 特指多输入节点时的情况
            assert len(x) == self.num_inputs, 'required inputs {}, give inputs {}'.format(self.num_inputs, len(x))
            single_batch_input_datas = self.engine.input_size / self.batch_size
            batch_input = np.zeros((self.batch_size, single_batch_input_datas), dtype=np.int8)

            node_data_shift = 0
            for l, node in enumerate(x):  # 取出每个输入节点的所有batch输入
                b = node.shape(0)
                if b == self.batch_size:    # 如果该输入节点数据的第一维和模型中batch size一致
                    node_data_nbytes = node[0].nbytes
                    node = node.reshape(b, -1)
                else:
                    node_data_nbytes = node.nbytes
                    node = node.flatten()
                node.dtype = np.int8
                batch_input[:, node_data_shift:node_data_shift+node_data_nbytes] = node
                node_data_shift += node_data_nbytes

            input = self.engine.input_tensor().from_numpy(batch_input).apu()
        outputs = self.output_list(input)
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
        if isinstance(x, dict):
            pred = self.seesion.run(self.output_names, x)
        else:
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