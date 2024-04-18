import math
import numpy as np
import cv2
import numbers
# import lyngor as lyn
import numpy as np
import argparse

from pathlib import Path
import time
from excuter import lynxiInfer, pad_to_batch

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from tqdm import tqdm

import os
VAL_NUM = os.getenv('VAL_NUM')

class ILSVRC_Dataset(Dataset):
    def __init__(self, dataset_root, val_txt, val_num=-1, is_rgb=True, transforms=None) -> None:
        super().__init__()
        self.is_rgb = is_rgb
        self.transforms = transforms
        self.root = dataset_root
        self.dataset_list = np.loadtxt(val_txt, str, delimiter='\t')
        if val_num > 0:
            self.dataset_list = self.dataset_list[:val_num]

    def __len__(self):
        return len(self.dataset_list)

    def __getitem__(self, index):
        file_label = self.dataset_list[index].split(' ')
        label = int(file_label[1])
        img_path = Path(self.root) / file_label[0]
        img = Image.open(str(img_path)).convert('RGB')
        
        if self.transforms is not None:
            img = self.transforms(img)

        return img, label

# resize
def resize(image, size, interpolation=cv2.INTER_LINEAR):
    assert isinstance(image, np.ndarray)

    if isinstance(size, int):
        h, w = image.shape[:2]
        if (w <= h and w == size) or (h <= w and h == size):
            return image
        if w < h:
            ow = size
            oh = int(size * h / w)
            return cv2.resize(image, (ow, oh), interpolation=interpolation)
        else:
            oh = size
            ow = int(size * w / h)
            return cv2.resize(image, (ow, oh), interpolation=interpolation)
    else:
        return cv2.resize(image, tuple(size[::-1]), interpolation=interpolation)

# crop
def crop(image, y, x, h, w):
    assert isinstance(image, np.ndarray)

    return image[y:y+h, x:x+w, :]

# center crop
def center_crop(image, size):
    assert isinstance(image, np.ndarray)

    if isinstance(size, numbers.Number):
        size = (int(size), int(size))

    h, w = image.shape[:2]
    oh, ow = size
    x = int(round((w - ow) / 2.))
    y = int(round((h - oh) / 2.))

    return crop(image, y, x, oh, ow)

@torch.no_grad()
def run_val_dataloader(
        model,
        dataset_root,
        val_txt='list_val.txt',
        use_normal=False,
        resize_size=256,
        crop_size=224,
        mean=None,
        variance=None,
        swap_rb=False,
        return_pt=False,
        batch_size=1,
        ):

    total = -1
    if VAL_NUM is not None and VAL_NUM.isdigit():
        total = int(VAL_NUM)

    if use_normal:
        val_transform = transforms.Compose([
                transforms.Resize(resize_size),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=variance),
            ])
    else:
        val_transform = transforms.Compose([
                transforms.Resize(resize_size),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
            ])

    val_dataset = ILSVRC_Dataset(dataset_root, val_txt, total, is_rgb=not swap_rb, transforms=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=2)

    count_TOP1 = 0
    count_TOP5 = 0
    total = len(val_dataset)
    # 根据环境变量配置项VAL_NUM来确定是否运行部分样本
    if VAL_NUM is not None and VAL_NUM.isdigit():
        total = int(VAL_NUM)

    for img, label in tqdm(val_loader):
        if not use_normal:    # apu infer
            img = img * 255
            input = img.numpy().astype(np.uint8).transpose((0, 2, 3, 1))
        else:
            if return_pt:
                input = img
            else:
                input = img.numpy()
        result = model(input)

        if isinstance(result, list):
            result = torch.from_numpy(result[0])
        
        if return_pt and isinstance(result, tuple):
            result = result[0]

        _, pred = result.topk(5, -1, True, True)
        pred = pred.t()
        correct = pred.eq(label.view(1, -1).expand_as(pred))

        correct_1 = correct[:1].view(-1).float().sum(0, keepdim=True)
        correct_5 = correct[:5].reshape(-1).float().sum(0, keepdim=True)
        count_TOP1 += correct_1
        count_TOP5 += correct_5

    top1 = float(count_TOP1) / float(total)
    top5 = float(count_TOP5) / float(total)

    return top1, top5

def multi_batch_loader(
        dataset_list,
        batch_size,
        dataset_root,
        resize_size,
        crop_size,

        ):
    batch_list = []
    label_list = []
    for batch in dataset_list:
        file_label = batch.split(' ')
        img_path = Path(dataset_root) / file_label[0]
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is None:
            print('read image: {} failed'.format(str(img_path)))
            continue
        img = resize(frame, resize_size)
        img = center_crop(img, crop_size)
        batch_list.append(img)
        label_list.append(int(file_label[1]))
        if len(batch_list) == batch_size:
            yield np.stack(batch_list), np.array(label_list)
            batch_list = []
            label_list = []

    if len(batch_list) > 0:
        yield np.stack(batch_list), np.array(label_list)

def run_val(
        model,
        dataset_root,
        val_txt='list_val.txt',
        use_normal=False,
        resize_size=256,
        crop_size=224,
        mean=None,
        variance=None,
        swap_rb=False,
        batch_size=1,
        return_pt=False,
        ):

    dataset_list = np.loadtxt(val_txt, str, delimiter='\t')
    count_TOP1 = 0
    count_TOP5 = 0
    total = dataset_list.size
    # 根据环境变量配置项VAL_NUM来确定是否运行部分样本
    if VAL_NUM is not None and VAL_NUM.isdigit():
        total = int(VAL_NUM)

    for (img, label) in tqdm(multi_batch_loader(dataset_list[:total], batch_size, dataset_root, resize_size, crop_size), total=math.ceil(total/batch_size)):
        label = torch.from_numpy(label)
        if swap_rb:
            img = img[..., ::-1]
        if use_normal:
            img = img.astype(np.float32)
            img[..., 0] = (img[..., 0] - mean[0]) / variance[0]
            img[..., 1] = (img[..., 1] - mean[1]) / variance[1]
            img[..., 2] = (img[..., 2] - mean[2]) / variance[2]
            img = img.transpose(0, 3, 1, 2)

        if return_pt:
            result = model(torch.from_numpy(img))
        else:
            img, valid_batch = pad_to_batch(img, batch_size)
            result = model(img)[0]

            result = torch.from_numpy(result[:valid_batch])
            result = result.reshape(valid_batch, -1)

        _, pred = result.topk(5, -1, True, True)
        pred = pred.t()
        correct = pred.eq(label.view(1, -1).expand_as(pred))

        correct_1 = correct[:1].view(-1).float().sum(0, keepdim=True)
        correct_5 = correct[:5].reshape(-1).float().sum(0, keepdim=True)
        count_TOP1 += correct_1
        count_TOP5 += correct_5

    top1 = float(count_TOP1) / float(total)
    top5 = float(count_TOP5) / float(total)

    return top1, top5

def infer_image(opt, lynmodule, img_path):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    imgresize = resize(img, opt.resize)
    imgcrop = center_crop(imgresize, opt.cropsize)

    srcData = imgcrop[np.newaxis,:,:,:]
    result = lynmodule(srcData)
    
    prob = np.squeeze(result)
    idx = np.argsort(-prob)
    return prob, idx

def infer_dataset(opt, modelpath):
    dataset = opt.dataset
    list_val = np.loadtxt(dataset + 'list_val.txt', str, delimiter='\t')
    lynmodule = lynxiInfer(modelpath, opt.device)
    
    count_TOP1 = 0
    count_TOP5 = 0
    for i in tqdm(range(list_val.size)):
        idx_FileVal = list_val[i].split(' ')
        prob, idx = infer_image(opt, lynmodule, dataset + idx_FileVal[0])
        
        # print(i, idx_FileVal[1], idx[0])
        if int(idx_FileVal[1]) == int(idx[0]):
            count_TOP1 = count_TOP1 + 1

        top_indx = np.argwhere(idx[:5] == int(idx_FileVal[1]))
        if top_indx.size != 0:
            count_TOP5 = count_TOP5 + 1

    top1 = float(count_TOP1) / float(list_val.size)
    top5 = float(count_TOP5) / float(list_val.size)
    
    return top1, top5

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-fp16', type=str, default='', help='model lyngor path')
    parser.add_argument('--model-int8', type=str, default='', help='model lyngor path')
    parser.add_argument('--dataset', type=str, default='../../../../../../dataset/ilsvrc2012/ILSVRC2012_val/', help='ILSVRC2012_val')
    parser.add_argument('--resize', type=int, default=256, help='resize')
    parser.add_argument('--cropsize', type=int, default=224, help='input size')
    parser.add_argument('--device', type=int, default=0, help='apu id')
    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parse_opt()

    start = time.time()
    fp16_top1, fp16_top5 = infer_dataset(opt, opt.model_fp16)
    end = time.time()
    print("fp16 model eva use time: ", end - start)

    # start = time.time()
    # int8_top1, int8_top5 = infer_dataset(opt, opt.model_int8)
    # end = time.time()
    # print("int8 model eva use time: ", end - start)

    f = open("accuracy.txt", "w")
    f.write("FP16" + "\n")
    f.write("TOP1 accuracy:" + str(fp16_top1) + "\n")
    f.write("TOP5 accuracy:" + str(fp16_top5) + "\n")
    # f.write("INT8" + "\n")
    # f.write("TOP1 accuracy:" + str(int8_top1) + "\n")
    # f.write("TOP5 accuracy:" + str(int8_top5) + "\n")
    f.close()