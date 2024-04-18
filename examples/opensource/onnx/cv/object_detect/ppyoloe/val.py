import sys, os

import cv2
import numpy as np
# 这行代码设置了numpy数组的打印格式，其中precision=4表示小数点后保留4位，
# suppress=True表示抑制小数点的科学计数法表示，linewidth=200表示每行的字符宽度为200。
np.set_printoptions(precision=4, suppress=True, linewidth=200)
from tqdm import tqdm

import paddle
import argparse

from pathlib import Path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'PaddleDetection'  # PaddleDetection root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from ppdet.metrics import COCOMetric
from ppdet.data import EvalReader, COCODataSet
from ppdet.modeling import MultiClassNMS

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, onnxInfer, pad_to_batch

class PPyoloe_val:
    def __init__(self, 
                 model_path, 
                 dataset_dir='./datasets/coco/',
                 image_dir='images/val2017',
                 anno_path='annotations/instances_val2017.json',
                 imgsz=[640, 640],
                 mean=[0.0, 0.0, 0.0],
                 std=[1.0, 1.0, 1.0],
                 batch_size=1,
                 IouType='bbox',
                 bias=0,
                 save_prediction_only=False,
                 classwise=False,
                 output_eval=None) -> None:
        
        self.mean = mean
        self.std = std

        self.model = None
        if 'Net_0' in model_path:
            self.model = lynxiInfer(model_path=model_path)
            self.use_apu = True
            self.use_onnx = False
            self.multi_input = False
            batch_size = self.model.batch_size
        elif '.onnx' in model_path:
            self.model = onnxInfer(model_path=model_path)
            self.use_onnx = True
            self.use_apu = False
            self.multi_input = len(self.model.input) != 1

        self.batch_size = batch_size
        reader_kwargs = {'sample_transforms': [{'Decode': {}}, {'Resize': {'target_size': imgsz, 'keep_ratio': False, 'interp': 2}}, {'NormalizeImage': {'mean': mean, 'std': std, 'norm_type': 'none'}}, {'Permute': {}}], 'batch_size': batch_size, 'num_classes': 80}

        self.dataset = COCODataSet(
                            dataset_dir=dataset_dir,
                            image_dir=image_dir,
                            anno_path=anno_path,
                            allow_empty=True,
                        )

        self._eval_batch_sampler = paddle.io.BatchSampler(
                                    self.dataset,
                                    batch_size=batch_size)
        self.loader = EvalReader(**reader_kwargs)(self.dataset,
                                                  1,    # worker_num
                                                  self._eval_batch_sampler)

        anno_file = self.dataset.get_anno()
        clsid2catid = {v: k for k, v in self.dataset.catid2clsid.items()}
        self._metrics = [
                    COCOMetric(
                        anno_file=anno_file,
                        clsid2catid=clsid2catid,
                        classwise=classwise,
                        output_eval=output_eval,
                        bias=bias,
                        IouType=IouType,
                        save_prediction_only=save_prediction_only)
                ]
        
        self._reset_metrics()

        self.nms = MultiClassNMS(score_threshold=0.01,
                                 nms_top_k=1000,
                                 keep_top_k=300,
                                 nms_threshold=0.7)

    def _reset_metrics(self):
        for metric in self._metrics:
            metric.reset()

    def pre_proposs(self):
        pass

    # 参考ppdet/modeling/heads/ppyoloe_head.py::post_process
    # ppdet/modeling/layers.py::MultiClassNMS
    def postprocess_paddle(self, preds, scale_factor):
        # import pdb; pdb.set_trace()
        scale_factor = paddle.Tensor(scale_factor)
        # scale bbox to origin
        scale_y, scale_x = paddle.split(scale_factor, 2, axis=-1)
        scale_factor = paddle.concat(
            [scale_x, scale_y, scale_x, scale_y],
            axis=-1).reshape([-1, 1, 4])
        pred_bboxes = paddle.Tensor(preds[:, :, :4])

        score = paddle.Tensor(preds[:, :, 4:]).transpose([0, 2, 1])

        pred_bboxes = pred_bboxes / scale_factor

        # cls、score、xyxy。
        bbox_pred, bbox_num, nms_keep_idx = self.nms(pred_bboxes, score) 
        return bbox_pred, bbox_num

    def run_val(self):
        for step_id, data in tqdm(enumerate(self.loader)):
            # import pdb; pdb.set_trace()
            if self.use_apu:
                mean = np.array(self.mean).reshape(1, 3, 1, 1)
                std = np.array(self.std).reshape(1, 3, 1, 1)
                im_input = (data['image'].numpy() * std + mean) * 255.0
                im_input = im_input.astype(np.uint8)
                im_input = im_input.transpose((0, 2, 3, 1))
                im_input, valid_batch = pad_to_batch(im_input, self.batch_size)
            if self.use_onnx:
                valid_batch = 1
                if not self.multi_input:
                    im_input = data['image'].numpy()
                else:
                    im_input = {'image': data['image'].numpy(),
                                'scale_factor': data['scale_factor'].numpy()}

            scale_factor = data['scale_factor'].numpy() # [b, 2]
            preds = self.model(im_input)

            if self.multi_input:
                output = preds[0][:valid_batch]
                num_det = preds[1][0]
            else:
                preds = preds[0][:valid_batch]
                output, num_det = self.postprocess_paddle(preds, scale_factor)

            if output is None:
                out_dict = {}
            else:
                out_dict = {'bbox': output, 
                            'bbox_num': num_det}
            for metric in self._metrics:
                metric.update(data, out_dict)

        for metric in self._metrics:
            metric.accumulate()
            metric.log()

        self._reset_metrics()

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model name')
    parser.add_argument('--dataset', type=str, default='./datasets/coco/', help='coco eval datasets path')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640, 640], help='input image size')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0, 0.0, 0.0], help='noram param')
    parser.add_argument('--std', nargs='+', type=float, default=[1.0, 1.0, 1.0], help='noram param')
    parser.add_argument('--batch_size', type=int, default=1, help='infer batch size')
    args = parser.parse_args()

    return args

if __name__ == '__main__':
    args = parse_opt()
    print(args)
    if len(args.mean) == 1:
        args.mean = [args.mean[0], args.mean[0], args.mean[0]]
    if len(args.std) == 1:
        args.std = [args.std[0], args.std[0], args.std[0]]
    val_class = PPyoloe_val(args.model,
                            dataset_dir=args.dataset,
                            mean=args.mean,
                            std=args.std,
                            batch_size=args.batch_size,
                            imgsz=args.imgsz,
                            )

    val_class.run_val()