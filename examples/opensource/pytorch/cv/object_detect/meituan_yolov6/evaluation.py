import argparse
import torch

import torch.distributed as dist
from torch.utils.data import dataloader, distributed

import os
import os.path as osp

from tqdm import tqdm
import numpy as np
import yaml
import json

import time

from pathlib import Path
import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer

ROOT = FILE.parents[0] / 'YOLOv6'  # YOLOv6 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative
from yolov6.core.evaler import Evaler
from yolov6.data.data_load import create_dataloader, TrainValDataLoader
from yolov6.data.datasets import TrainValDataset, IMG_FORMATS, img2label_paths
from yolov6.utils.nms import non_max_suppression
from yolov6.utils.general import increment_name, check_img_size
from yolov6.utils.events import LOGGER
from yolov6.utils.torch_utils import torch_distributed_zero_first

from multiprocessing.pool import Pool

# 方便使用mini-coco数据集，替换原先TrainValDataset中读取整个image文件夹的方式
class LynxiTrainValDataset(TrainValDataset):
    def __init__(
            self,
            img_dir,
            img_size=640,
            batch_size=16,
            augment=False,
            hyp=None,
            rect=False,
            check_images=False,
            check_labels=False,
            stride=32,
            pad=0.0,
            rank=-1,
            data_dict=None,
            task="train",
            specific_shape = False,
            height=1088,
            width=1920,
            cache_ram=False
            ):

        assert task.lower() in ("train", "val", "test", "speed"), f"Not supported task: {task}"
        tik = time.time()
        self.__dict__.update(locals())
        self.main_process = self.rank in (-1, 0)
        self.task = self.task.capitalize()
        self.class_names = data_dict["names"]
        self.img_paths, self.labels = self.get_imgs_labels_lynxi(self.img_dir)
        self.rect = rect
        self.specific_shape = specific_shape
        self.target_height = height
        self.target_width = width
        self.cache_ram = cache_ram
        if self.cache_ram:
            self.num_imgs = len(self.img_paths)
            self.imgs = [None] * self.num_imgs
            self.cache_images(num_imgs=self.num_imgs)

        if self.rect:
            shapes = [self.img_info[p]["shape"] for p in self.img_paths]
            self.shapes = np.array(shapes, dtype=np.float64)
            if dist.is_initialized():
                # in DDP mode, we need to make sure all images within batch_size * gpu_num
                # will resized and padded to same shape.
                sample_batch_size = self.batch_size * dist.get_world_size()
            else:
                sample_batch_size = self.batch_size
            self.batch_indices = np.floor(
                np.arange(len(shapes)) / sample_batch_size
            ).astype(
                np.int_
            )  # batch indices of each image

            self.sort_files_shapes()

        tok = time.time()

        if self.main_process:
            LOGGER.info(f"%.1fs for dataset initialization." % (tok - tik))

    def get_imgs_labels_lynxi(self, img_dirs):
        if not isinstance(img_dirs, list):
            img_dirs = [img_dirs]
        # we store the cache img file in the first directory of img_dirs
        valid_img_record = osp.join(
            osp.dirname(img_dirs[0]), "." + osp.basename(img_dirs[0]) + "_cache.json"
        )
        NUM_THREADS = min(8, os.cpu_count())
        img_paths = []
        for img_dir in img_dirs:
            assert osp.exists(img_dir), f"{img_dir} is an invalid directory path!"
            # img_paths += glob.glob(osp.join(img_dir, "**/*"), recursive=True)
            # read val2017.txt
            val_txt_file = Path(img_dir) / "../../val2017.txt"
            img_pa = np.loadtxt(val_txt_file, str, delimiter='\t')
            img_pa = [str(val_txt_file.resolve().parent) + "/" + x for x in img_pa]
            img_paths += img_pa

        img_paths = sorted(
            p for p in img_paths if p.split(".")[-1].lower() in IMG_FORMATS and os.path.isfile(p)
        )

        assert img_paths, f"No images found in {img_dir}."
        img_hash = self.get_hash(img_paths)
        LOGGER.info(f'img record infomation path is:{valid_img_record}')
        if osp.exists(valid_img_record):
            with open(valid_img_record, "r") as f:
                cache_info = json.load(f)
                if "image_hash" in cache_info and cache_info["image_hash"] == img_hash:
                    img_info = cache_info["information"]
                else:
                    self.check_images = True
        else:
            self.check_images = True

        # check images
        if self.check_images and self.main_process:
            img_info = {}
            nc, msgs = 0, []  # number corrupt, messages
            LOGGER.info(
                f"{self.task}: Checking formats of images with {NUM_THREADS} process(es): "
            )
            with Pool(NUM_THREADS) as pool:
                pbar = tqdm(
                    pool.imap(TrainValDataset.check_image, img_paths),
                    total=len(img_paths),
                )
                for img_path, shape_per_img, nc_per_img, msg in pbar:
                    if nc_per_img == 0:  # not corrupted
                        img_info[img_path] = {"shape": shape_per_img}
                    nc += nc_per_img
                    if msg:
                        msgs.append(msg)
                    pbar.desc = f"{nc} image(s) corrupted"
            pbar.close()
            if msgs:
                LOGGER.info("\n".join(msgs))

            cache_info = {"information": img_info, "image_hash": img_hash}
            # save valid image paths.
            with open(valid_img_record, "w") as f:
                json.dump(cache_info, f)

        # check and load anns

        img_paths = list(img_info.keys())
        label_paths = img2label_paths(img_paths)
        assert label_paths, f"No labels found."
        label_hash = self.get_hash(label_paths)
        if "label_hash" not in cache_info or cache_info["label_hash"] != label_hash:
            self.check_labels = True

        if self.check_labels:
            cache_info["label_hash"] = label_hash
            nm, nf, ne, nc, msgs = 0, 0, 0, 0, []  # number corrupt, messages
            LOGGER.info(
                f"{self.task}: Checking formats of labels with {NUM_THREADS} process(es): "
            )
            with Pool(NUM_THREADS) as pool:
                pbar = pool.imap(
                    TrainValDataset.check_label_files, zip(img_paths, label_paths)
                )
                pbar = tqdm(pbar, total=len(label_paths)) if self.main_process else pbar
                for (
                    img_path,
                    labels_per_file,
                    nc_per_file,
                    nm_per_file,
                    nf_per_file,
                    ne_per_file,
                    msg,
                ) in pbar:
                    if nc_per_file == 0:
                        img_info[img_path]["labels"] = labels_per_file
                    else:
                        img_info.pop(img_path)
                    nc += nc_per_file
                    nm += nm_per_file
                    nf += nf_per_file
                    ne += ne_per_file
                    if msg:
                        msgs.append(msg)
                    if self.main_process:
                        pbar.desc = f"{nf} label(s) found, {nm} label(s) missing, {ne} label(s) empty, {nc} invalid label files"
            if self.main_process:
                pbar.close()
                with open(valid_img_record, "w") as f:
                    json.dump(cache_info, f)
            if msgs:
                LOGGER.info("\n".join(msgs))
            if nf == 0:
                LOGGER.warning(
                    f"WARNING: No labels found in {osp.dirname(img_paths[0])}. "
                )

        if self.task.lower() == "val":
            if self.data_dict.get("is_coco", False): # use original json file when evaluating on coco dataset.
                assert osp.exists(self.data_dict["anno_path"]), "Eval on coco dataset must provide valid path of the annotation file in config file: data/coco.yaml"
            else:
                assert (
                    self.class_names
                ), "Class names is required when converting labels to coco format for evaluating."
                save_dir = osp.join(osp.dirname(osp.dirname(img_dirs[0])), "annotations")
                if not osp.exists(save_dir):
                    os.mkdir(save_dir)
                save_path = osp.join(
                    save_dir, "instances_" + osp.basename(img_dirs[0]) + ".json"
                )
                TrainValDataset.generate_coco_format_labels(
                    img_info, self.class_names, save_path
                )

        img_paths, labels = list(
            zip(
                *[
                    (
                        img_path,
                        np.array(info["labels"], dtype=np.float32)
                        if info["labels"]
                        else np.zeros((0, 5), dtype=np.float32),
                    )
                    for img_path, info in img_info.items()
                ]
            )
        )
        self.img_info = img_info
        LOGGER.info(
            f"{self.task}: Final numbers of valid images: {len(img_paths)}/ labels: {len(labels)}. "
        )
        return img_paths, labels

# 替换原先create_dataloader中调用TrainValDataset的位置为LynxiTrainValDataset
def create_dataloader_lynxi(
    path,
    img_size,
    batch_size,
    stride,
    hyp=None,
    augment=False,
    check_images=False,
    check_labels=False,
    pad=0.0,
    rect=False,
    rank=-1,
    workers=8,
    shuffle=False,
    data_dict=None,
    task="Train",
    specific_shape=False,
    height=1088,
    width=1920,
    cache_ram=False
    ):
    """Create general dataloader.

    Returns dataloader and dataset
    """
    if rect and shuffle:
        LOGGER.warning(
            "WARNING: --rect is incompatible with DataLoader shuffle, setting shuffle=False"
        )
        shuffle = False
    with torch_distributed_zero_first(rank):
        dataset = LynxiTrainValDataset(
            path,
            img_size,
            batch_size,
            augment=augment,
            hyp=hyp,
            rect=rect,
            check_images=check_images,
            check_labels=check_labels,
            stride=int(stride),
            pad=pad,
            rank=rank,
            data_dict=data_dict,
            task=task,
            specific_shape = specific_shape,
            height=height,
            width=width,
            cache_ram=cache_ram
        )

    batch_size = min(batch_size, len(dataset))
    workers = min(
        [
            os.cpu_count() // int(os.getenv("WORLD_SIZE", 1)),
            batch_size if batch_size > 1 else 0,
            workers,
        ]
    )  # number of workers
    # in DDP mode, if GPU number is greater than 1, and set rect=True,
    # DistributedSampler will sample from start if the last samples cannot be assigned equally to each
    # GPU process, this might cause shape difference in one batch, such as (384,640,3) and (416,640,3)
    # will cause exception in collate function of torch.stack.
    drop_last = rect and dist.is_initialized() and dist.get_world_size() > 1
    sampler = (
        None if rank == -1 else distributed.DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last)
    )
    return (
        TrainValDataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle and sampler is None,
            num_workers=workers,
            sampler=sampler,
            pin_memory=True,
            collate_fn=TrainValDataset.collate_fn,
        ),
        dataset,
    )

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
                self.batch_size = model.batch_size
                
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
            dataloader = create_dataloader_lynxi(self.data[task if task in ('train', 'val', 'test') else 'val'],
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
                zeros = torch.zeros(self.batch_size - nb_img, 3, *imgs.shape[2:], dtype=imgs.dtype)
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
                out = model(imgs)[0][:nb_img]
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
    