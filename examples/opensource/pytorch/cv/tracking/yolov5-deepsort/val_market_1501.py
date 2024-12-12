# -*- coding: utf-8 -*-
from __future__ import print_function, division

import numpy as np
import torch

import argparse

import time, os, sys
import cv2

from pathlib import Path
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT / 'Yolov5_StrongSORT_OSNet') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet'))  # add ROOT to PATH
if str(ROOT / 'Yolov5_StrongSORT_OSNet/yolov5') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/yolov5'))  # add yolov5 ROOT to PATH
if str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort') not in sys.path:
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort'))  # add strong_sort ROOT to PATH
    sys.path.append(str(ROOT / 'Yolov5_StrongSORT_OSNet/strong_sort/deep/reid'))  # add strong_sort/deep/reid ROOT to PATH
if str(ROOT.parents[5] / 'python') not in sys.path:
    sys.path.append(str(ROOT.parents[5] / 'python'))
ROOT = Path(os.path.relpath(ROOT / 'Yolov5_StrongSORT_OSNet', Path.cwd()))  # relative

from strong_sort.reid_multibackend import ReIDDetectMultiBackend

from excuter import lynxiInfer

def get_data(imagePath, resize=None):
    img = cv2.imread(imagePath)
    img = img[:,:,::-1] # BGR2RGB
    if resize is not None:
        img = cv2.resize(img, resize)
    return [img]

def get_batch(image_set, resize=None):
    imgs = []
    for p in image_set:
        img = get_data(p, resize)[0]
        imgs.append(img)
    return imgs

def load_model(weight, device):
    model = ReIDDetectMultiBackend(weights=Path(weight), device=device)
    return model

@torch.no_grad()
def extract_feature(model, imageSets, batch=1):
    count = 0
    features = []
    num_imgs = len(imageSets)

    # 创建tqdm进度条迭代器
    progress_bar = tqdm(total=num_imgs)

    while (count + batch) <= num_imgs:
        imgs = get_batch(imageSets[count:count+batch])

        f = model(imgs).cpu().detach()
        features.append(f)
        count += batch
        progress_bar.update(batch)
    if count < num_imgs:
        imgs = get_batch(imageSets[count:])

        f = model(imgs).cpu().detach()
        features.append(f)
        progress_bar.update(num_imgs-count)
    features = torch.cat(features, 0)
    normalize = False
    if normalize:
        features = F.normalize(features, p=2, dim=1)
    return features

def extract_feature_apu(model, imageSets, batch=1, imgsz=(256, 128)):
    count = 0
    features = []
    num_imgs = len(imageSets)

    # 创建tqdm进度条迭代器
    progress_bar = tqdm(total=num_imgs)

    while (count + batch) <= num_imgs:
        imgs_list = get_batch(imageSets[count:count+batch], resize=(imgsz[1], imgsz[0]))
        imgs = np.stack(imgs_list)

        apu_each = model(imgs)[0]
        features.append(torch.from_numpy(apu_each))
        count += batch
        progress_bar.update(batch)
    if count < num_imgs:
        last_ = num_imgs - count
        imgs_list = get_batch(imageSets[count:], resize=(imgsz[1], imgsz[0]))
        imgs = np.stack(imgs_list)

        # 补足不够batch的部分
        input_ = np.zeros((batch, imgsz[0], imgsz[1], 3), dtype=np.uint8)
        input_[:last_, ...] = imgs

        apu = model(input_)[0]
        apu = apu[:last_, ...]

        features.append(torch.from_numpy(apu))
        progress_bar.update(last_)

    features = torch.cat(features, 0)

    normalize = False
    if normalize:
        features = F.normalize(features, p=2, dim=1)
    return features

from torch.nn import functional as F
def cosine_distance(input1, input2):
    """Computes cosine distance.

    Args:
        input1 (torch.Tensor): 2-D feature matrix.
        input2 (torch.Tensor): 2-D feature matrix.

    Returns:
        torch.Tensor: distance matrix.
    """
    input1_normed = F.normalize(input1, p=2, dim=1)
    input2_normed = F.normalize(input2, p=2, dim=1)
    distmat = torch.mm(input1_normed, input2_normed.t())
    return distmat

def euclidean_squared_distance(input1, input2):
    """Computes euclidean squared distance.

    Args:
        input1 (torch.Tensor): 2-D feature matrix.
        input2 (torch.Tensor): 2-D feature matrix.

    Returns:
        torch.Tensor: distance matrix.
    """
    m, n = input1.size(0), input2.size(0)
    mat1 = torch.pow(input1, 2).sum(dim=1, keepdim=True).expand(m, n)
    mat2 = torch.pow(input2, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    distmat = mat1 + mat2
    distmat.addmm_(input1, input2.t(), beta=1, alpha=-2)
    return distmat

def eval_market1501(distmat, q_pids, g_pids, q_camids, g_camids, max_rank):
    """Evaluation with market1501 metric
    Key: for each query identity, its gallery images from the same camera view are discarded.
    """
    num_q, num_g = distmat.shape

    if num_g < max_rank:
        max_rank = num_g
        print(
            'Note: number of gallery samples is quite small, got {}'.
            format(num_g)
        )

    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    # compute cmc curve for each query
    all_cmc = []
    all_AP = []
    num_valid_q = 0. # number of valid query

    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        # remove gallery samples that have the same pid and camid with query
        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)

        # compute cmc curve
        raw_cmc = matches[q_idx][
            keep] # binary vector, positions with value 1 are correct matches
        if not np.any(raw_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = raw_cmc.cumsum()
        cmc[cmc > 1] = 1

        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        num_rel = raw_cmc.sum()
        tmp_cmc = raw_cmc.cumsum()
        tmp_cmc = [x / (i+1.) for i, x in enumerate(tmp_cmc)]
        tmp_cmc = np.asarray(tmp_cmc) * raw_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, 'Error: all query identities do not appear in gallery'

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    return all_cmc, mAP

import re
import glob
import os.path as osp
def process_dir(dir_path, relabel=False):
    img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
    pattern = re.compile(r'([-\d]+)_c(\d)')

    data = []
    imgs_path = []
    pids = []
    camids = []
    for img_path in img_paths:
        pid, camid = map(int, pattern.search(img_path).groups())
        if pid == -1:
            continue # junk images are just ignored
        assert 0 <= pid <= 1501 # pid == 0 means background
        assert 1 <= camid <= 6
        camid -= 1 # index starts from 0

        imgs_path.append(img_path)
        pids.append(pid)
        camids.append(camid)

    return imgs_path, np.array(pids), np.array(camids)

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='', help='market_1501 dataset path')
    parser.add_argument('--model', type=str, default='', help='val model path(s)')
    parser.add_argument('--batch_size', type=int, default=1,help='infer batch size')
    args = parser.parse_args()
    return args

if __name__ == '__main__':

    args = parser_args()
    batch_size = args.batch_size

    use_apu = False
    model = None
    dataset_extract = None
    if 'Net_0' in args.model:
        model = lynxiInfer(args.model, deviceId=0)
        use_apu = True
        batch_size = model.batch_size
        dataset_extract = extract_feature_apu
    else:
        device = torch.device('cpu')
        model = load_model(args.model, device)
        use_apu = False
        dataset_extract = extract_feature

    test_set, test_label, test_cam = process_dir(str(Path(args.data) / 'bounding_box_test'))
    query_set, query_label, query_cam = process_dir(str(Path(args.data) / 'query'))

    print(test_cam.shape)
    print(query_cam.shape)

    # Extract feature
    print('start test')
    test_feature = dataset_extract(model, test_set, batch_size)
    print('Done, obtained {}-by-{} matrix'.format(test_feature.size(0), test_feature.size(1)))
    print('start query')
    query_feature = dataset_extract(model, query_set, batch_size)
    print('Done, obtained {}-by-{} matrix'.format(query_feature.size(0), query_feature.size(1)))

    # dis_mat = cosine_distance(query_feature, test_feature)

    print_name = 'torch' if not use_apu else 'apu'
    print_name = print_name + '_quant' if 'quant' in args.model else print_name

    dis_mat = euclidean_squared_distance(query_feature, test_feature)
    dis_mat = dis_mat.numpy()

    cmc, mAP = eval_market1501(dis_mat, query_label, test_label, query_cam, test_cam, 50)

    print("{} val:".format(print_name))
    print("top1: {}".format(cmc[1]))
    print("top5: {}".format(cmc[5]))
    print("top10: {}".format(cmc[10]))
    print("map: {}".format(mAP))