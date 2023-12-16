import argparse
import torch

import os
import os.path as osp

from tqdm import tqdm
import numpy as np
import yaml

import time

from pathlib import Path
import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, torchInfer

ROOT = FILE.parents[0] / 'YOLOv6'  # YOLOv6 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative
from yolov6.core.evaler import Evaler
from yolov6.data.data_load import create_dataloader
from yolov6.utils.nms import non_max_suppression
from yolov6.utils.general import increment_name, check_img_size

class Evaler_lynxi(Evaler):
    def __init__(self,
                 data,
                 batch_size=32,
                 img_size=640,
                 conf_thres=0.03,
                 iou_thres=0.65,
                 device='',
                 half=True,
                 save_dir='',
                 shrink_size=640,
                 infer_on_rect=False,
                 verbose=False,
                 do_coco_metric=True,
                 do_pr_metric=False,
                 plot_curve=True,
                 plot_confusion_matrix=False,
                 specific_shape=False,
                 height=640,
                 width=640
                 ):
        super().__init__(data,
                         batch_size,
                         img_size,
                         conf_thres,
                         iou_thres,
                         device,
                         half,
                         save_dir,
                         shrink_size,
                         infer_on_rect,
                         verbose,
                         do_coco_metric,
                         do_pr_metric,
                         plot_curve,
                         plot_confusion_matrix,
                         specific_shape,
                         height,
                         width
                         )

    @staticmethod
    def reload_dataset_lynxi(data, task='val'):
        with open(data, errors='ignore') as yaml_file:
            data = yaml.safe_load(yaml_file)
        task = 'test' if task == 'test' else 'val'
        data[task] = str(FILE.parent / "datasets" / data[task][1:])
        data['anno_path'] = str(FILE.parent / "datasets" / data['anno_path'][1:])
        path = data.get(task, 'val')
        if not isinstance(path, list):
            path = [path]
        for p in path:
            if not os.path.exists(p):
                raise Exception(f'Dataset path {p} not found.')
        return data

    def eval_lynxi(self, model_path, device_id=0, stride=32):
        self.stride = stride
        def init_model(model_path, device_id):
            use_lynxi = False
            self.use_x7 = False
            if "Net_0" in model_path:
                self.use_x7 = '_x7' in model_path
                model = lynxiInfer(model_path=model_path, deviceId=device_id, cover_type=not self.use_x7)
                use_lynxi = True
                
            else:
                from yolov6.utils.checkpoint import load_checkpoint
                from yolov6.models.effidehead import Detect as NormDetect
                from yolov6.models.heads.effidehead_lite import Detect as LiteDetect

                from torch.onnx import utils
                utils.__IN_ONNX_EXPORT = True

                model = load_checkpoint(model_path, map_location=self.device)

                # switch to deploy
                from yolov6.layers.common import RepVGGBlock
                for layer in model.modules():
                    if isinstance(layer, RepVGGBlock):
                        layer.switch_to_deploy()
                    elif isinstance(layer, torch.nn.Upsample) and not hasattr(layer, 'recompute_scale_factor'):
                        layer.recompute_scale_factor = None  # torch 1.11.0 compatibility

                for k, m in model.named_modules():
                    if isinstance(m, (NormDetect, LiteDetect)):
                        m.export = False

                model.eval()

                use_lynxi = False
            return model, use_lynxi
    
        def init_data(dataloader, task):
            self.is_coco = self.data.get("is_coco", False)
            self.ids = self.coco80_to_coco91_class() if self.is_coco else list(range(1000))
            rect = False
            pad = 0.5 if rect else 0.0
            dataloader = create_dataloader(self.data[task if task in ('train', 'val', 'test') else 'val'],
                                           self.img_size, self.batch_size, self.stride, check_labels=True, pad=pad, rect=rect,
                                           data_dict=self.data, task=task)[0]
            return dataloader

        model, use_lynxi = init_model(model_path, device_id)
        # self.batch_size = model.batch_size

        dataloader = init_data(None,'val')
        self.speed_result = torch.zeros(4, device=self.device)
        pred_results = []
        pbar = tqdm(dataloader, desc="Inferencing model in validation dataset.")

        for i, (imgs, targets, paths, shapes) in enumerate(pbar):
            nb_img = imgs.shape[0]
            if nb_img != self.batch_size:
                # pad to tensorrt model setted batch size
                zeros = torch.zeros(self.batch_size - nb_img, 3, *imgs.shape[2:])
                imgs = torch.cat([imgs, zeros],0)
            t1 = time.time()
            if use_lynxi:
                imgs = imgs.permute(0, 2, 3, 1).numpy()
            else:
                imgs = imgs.to(self.device, non_blocking=True)
                imgs = imgs.half() if self.half else imgs.float()
                imgs /= 255                

            self.speed_result[1] += time.time() - t1  # pre-process time

            # inference
            t2 = time.time()
            if use_lynxi:
                out = model(imgs)[0]
                if self.use_x7:
                    idx = np.ascontiguousarray(out[:, :, 5:6])
                    idx.dtype = np.uint16
                    out[:, :, 5:6] = idx.astype("float16")
                outputs = torch.from_numpy(out).float()
            else:
                outputs, _ = model(imgs)
            self.speed_result[2] += time.time() - t2  # inference time

            # post-process
            t3 = time.time()
            outputs = non_max_suppression(outputs, self.conf_thres, self.iou_thres, multi_label=True, use_x7=self.use_x7)
            self.speed_result[3] += time.time() - t3  # post-process time
            self.speed_result[0] += len(outputs)

            # save result
            pred_results.extend(self.convert_to_coco_format(outputs, imgs, paths, shapes, self.ids))

            # for tensorboard visualization, maximum images to show: 8
            if i == 0:
                vis_num = min(len(imgs), 8)
                vis_outputs = outputs[:vis_num]
                vis_paths = paths[:vis_num]

        return pred_results, vis_outputs, vis_paths, dataloader

def parser_args():
    ######################################################################
    # Argument
    # ---------
    parser = argparse.ArgumentParser(description='Testing')
    parser.add_argument('--weight', default='', type=str, help='model')
    parser.add_argument('--data', type=str, default='./data/coco.yaml', help='dataset.yaml path')
    parser.add_argument('--batch-size', default=1, type=int, help='batch size')
    parser.add_argument('--save_dir', type=str, default='runs/val/', help='evaluation save dir')
    parser.add_argument('--name', type=str, default='exp', help='save evaluation results to save_dir/name')
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.03, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.65, help='NMS IoU threshold')
    parser.add_argument('--task', default='val', help='val, test, or speed')

    args = parser.parse_args()
    return args

if __name__ == '__main__':
    opt = parser_args()

     # task
    Evaler_lynxi.check_task(opt.task)
    if opt.task == 'train':
        save_dir = opt.save_dir
    else:
        save_dir = str(increment_name(osp.join(opt.save_dir, opt.name)))
        os.makedirs(save_dir, exist_ok=True)

    # check the threshold value, reload device/half/data according task
    Evaler_lynxi.check_thres(opt.conf_thres, opt.iou_thres, opt.task)
    device = torch.device("cpu")

    dummy_model = torch.zeros(0)
    data = Evaler_lynxi.reload_dataset_lynxi(opt.data) if isinstance(opt.data, str) else opt.data

    img_size = check_img_size(opt.img_size, 32, floor=256)
    # init
    val = Evaler_lynxi(data, opt.batch_size, img_size, opt.conf_thres, \
                opt.iou_thres, device, False, save_dir)
    
    with torch.no_grad():

        pred_results, vis_outputs, vis_paths, dataloader = val.eval_lynxi(opt.weight)
        eval_result = val.eval_model(pred_results, dummy_model, dataloader, opt.task)
    