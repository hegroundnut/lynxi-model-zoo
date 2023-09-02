import math
import numpy as np
import cv2
import numbers
# import lyngor as lyn
import numpy as np
import argparse

from pathlib import Path
import time
from excuter import lynxiInfer

from tqdm import tqdm

import os
VAL_NUM = os.getenv('VAL_NUM')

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
        ):

    dataset_list = np.loadtxt(val_txt, str, delimiter='\t')
    count_TOP1 = 0
    count_TOP5 = 0
    total = dataset_list.size
    # 根据环境变量配置项VAL_NUM来确定是否运行部分样本
    if VAL_NUM is not None and VAL_NUM.isdigit():
        total = int(VAL_NUM)

    for i in tqdm(range(total)):
        file_label = dataset_list[i].split(' ')
        img_path = Path(dataset_root) / file_label[0]
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is None:
            print('read image: {} failed'.format(str(img_path)))
            continue
        img = resize(frame, resize_size)
        img = center_crop(img, crop_size)
        if swap_rb:
            img = img[:, :, ::-1]

        if use_normal:
            img = img.astype(np.float32)
            img[:, :, 0] = (img[:, :, 0] - mean[0]) / variance[0]
            img[:, :, 1] = (img[:, :, 1] - mean[1]) / variance[1]
            img[:, :, 2] = (img[:, :, 2] - mean[2]) / variance[2]
            img = img.transpose(2, 0, 1)

        input = img[np.newaxis, :, :, :]
        result = model(input)

        prob = np.squeeze(result)
        idx = np.argsort(-prob)

        # print(file_label[1], idx[0])

        if int(file_label[1]) == int(idx[0]):
            count_TOP1 = count_TOP1 + 1

        top_indx = np.argwhere(idx[:5] == int(file_label[1]))
        if top_indx.size != 0:
            count_TOP5 = count_TOP5 + 1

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