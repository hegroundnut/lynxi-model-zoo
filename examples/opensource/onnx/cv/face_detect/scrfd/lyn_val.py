# -*- coding: utf-8 -*-
# @Organization  : insightface.ai
# @Author        : Jia Guo
# @Time          : 2021-09-18
# @Function      : 

from __future__ import division
import datetime
import numpy as np
import os
import os.path as osp
import cv2
import sys

from tqdm import tqdm
import argparse

from pathlib import Path

import onnxruntime
onnxruntime.set_default_logger_severity(3)

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
# print(PYTHON_COMMON_ROOT)
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, onnxInfer

def softmax(z):
    assert len(z.shape) == 2
    s = np.max(z, axis=1)
    s = s[:, np.newaxis] # necessary step to do broadcasting
    e_x = np.exp(z - s)
    div = np.sum(e_x, axis=1)
    div = div[:, np.newaxis] # dito
    return e_x / div

def distance2bbox(points, distance, max_shape=None):
    """Decode distance prediction to bounding box.

    Args:
        points (Tensor): Shape (n, 2), [x, y].
        distance (Tensor): Distance from the given point to 4
            boundaries (left, top, right, bottom).
        max_shape (tuple): Shape of the image.

    Returns:
        Tensor: Decoded bboxes.
    """
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = x1.clamp(min=0, max=max_shape[1])
        y1 = y1.clamp(min=0, max=max_shape[0])
        x2 = x2.clamp(min=0, max=max_shape[1])
        y2 = y2.clamp(min=0, max=max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)

def distance2kps(points, distance, max_shape=None):
    """Decode distance prediction to bounding box.

    Args:
        points (Tensor): Shape (n, 2), [x, y].
        distance (Tensor): Distance from the given point to 4
            boundaries (left, top, right, bottom).
        max_shape (tuple): Shape of the image.

    Returns:
        Tensor: Decoded bboxes.
    """
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i%2] + distance[:, i]
        py = points[:, i%2+1] + distance[:, i+1]
        if max_shape is not None:
            px = px.clamp(min=0, max=max_shape[1])
            py = py.clamp(min=0, max=max_shape[0])
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)

def preprocess(img, input_size=[640, 640]):
    im_ratio = float(img.shape[0]) / img.shape[1]
    model_ratio = float(input_size[1]) / input_size[0]
    if im_ratio>model_ratio:
        new_height = input_size[1]
        new_width = int(new_height / im_ratio)
    else:
        new_width = input_size[0]
        new_height = int(new_width * im_ratio)
    det_scale = float(new_height) / img.shape[0]
    resized_img = cv2.resize(img, (new_width, new_height))
    det_img = np.zeros( (input_size[1], input_size[0], 3), dtype=np.uint8 )
    det_img[:new_height, :new_width, :] = resized_img
    det_img = det_img[np.newaxis, :, :, ::-1]   # BGR2RGB and NHWC
    return det_img, det_scale

center_cache = {}
def post_process(net_outs, input_height=640, input_width=640, threshold=0.5):
    global center_cache
    fmc = 3
    feat_stride_fpn = [8, 16, 32]
    num_anchors = 2
    use_kps = True

    scores_list = []
    bboxes_list = []
    kpss_list = []

    for idx, stride in enumerate(feat_stride_fpn):
        scores = net_outs[idx]
        bbox_preds = net_outs[idx+fmc]
        bbox_preds = bbox_preds * stride
        if use_kps:
            kps_preds = net_outs[idx+fmc*2] * stride
        height = input_height // stride
        width = input_width // stride
        K = height * width
        key = (height, width, stride)
        if key in center_cache:
            anchor_centers = center_cache[key]
        else:
            #solution-1, c style:
            #anchor_centers = np.zeros( (height, width, 2), dtype=np.float32 )
            #for i in range(height):
            #    anchor_centers[i, :, 1] = i
            #for i in range(width):
            #    anchor_centers[:, i, 0] = i

            #solution-2:
            #ax = np.arange(width, dtype=np.float32)
            #ay = np.arange(height, dtype=np.float32)
            #xv, yv = np.meshgrid(np.arange(width), np.arange(height))
            #anchor_centers = np.stack([xv, yv], axis=-1).astype(np.float32)

            #solution-3:
            anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            #print(anchor_centers.shape)

            anchor_centers = (anchor_centers * stride).reshape( (-1, 2) )
            anchor_centers = np.stack([anchor_centers]*num_anchors, axis=1).reshape( (-1,2) )
            if len(center_cache)<100:
                center_cache[key] = anchor_centers

        pos_inds = np.where(scores>=threshold)[0]
        bboxes = distance2bbox(anchor_centers, bbox_preds)
        pos_scores = scores[pos_inds]
        pos_bboxes = bboxes[pos_inds]
        scores_list.append(pos_scores)
        bboxes_list.append(pos_bboxes)
        if use_kps:
            kpss = distance2kps(anchor_centers, kps_preds)
            #kpss = kps_preds
            kpss = kpss.reshape( (kpss.shape[0], -1, 2) )
            pos_kpss = kpss[pos_inds]
            kpss_list.append(pos_kpss)
    return scores_list, bboxes_list, kpss_list

def nms(dets, thresh=0.4):
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]

    return keep

def detect(model, img, input_height=640, input_width=640, threshold=0.5, nms_th=0.4, use_apu=False, mean=127.5, std=128.0):

    input, det_scale = preprocess(img, [input_width, input_height])

    if not use_apu:
        input = input.astype(np.float32)
        input = (input - mean) / std
        input = input.transpose(0, 3, 1, 2)

    net_outs = model(input)
    assert len(net_outs) == 9, "output nodes num error"
    use_kps = True

    scores_list, bboxes_list, kpss_list = post_process(net_outs, input_height, input_width, threshold)

    scores = np.vstack(scores_list)
    scores_ravel = scores.ravel()
    order = scores_ravel.argsort()[::-1]
    bboxes = np.vstack(bboxes_list) / det_scale
    if use_kps:
        kpss = np.vstack(kpss_list) / det_scale
    pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
    pre_det = pre_det[order, :]
    keep = nms(pre_det, nms_th)
    det = pre_det[keep, :]
    if use_kps:
        kpss = kpss[order,:,:]
        kpss = kpss[keep,:,:]
    else:
        kpss = None

    return det, kpss    

def draw_box(im, boxes, landmarks=None):
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(boxes.shape[0]):
        box = boxes[i]
        ibox = box[0:4].copy().astype(np.int)
        cv2.rectangle(im, (ibox[0], ibox[1]), (ibox[2], ibox[3]),
                        (255, 0, 0), 2)

        blur = box[4]
        k = "%.3f" % blur
        cv2.putText(im, k, (ibox[0] + 2, ibox[1] + 14), font, 0.6,
                    (0, 255, 0), 2)

        if landmarks is not None:
            for l in range(5):
                color = (0, 255, 0)
                landmark = landmarks[i]
                pp = (int(landmark[l][0]), int(landmark[l][1]))
                cv2.circle(im, (pp[0], pp[1]), 1, color, 2)
    filename = './test_img_apu.jpg'
    cv2.imwrite(filename, im)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='runs/train/exp5/weights/last.pt', help='model.pt path(s)')
    parser.add_argument('--imgsize', nargs='+', type=int, default=[640, 640], help='inference size (h, w)')
    parser.add_argument('--conf-thres', type=float, default=0.02, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.4, help='IOU threshold for NMS')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--save_folder', default='./widerface_evaluate/widerface_txt/', type=str, help='Dir to save txt results')
    parser.add_argument('--dataset_folder', default='../WiderFace/val/images/', type=str, help='dataset path')
    parser.add_argument('--folder_pict', default='/yolov5-face/data/widerface/val/wider_val.txt', type=str, help='folder_pict')
    opt = parser.parse_args()
    print(opt)

    use_apu = 'Net_0' in str(opt.weights)
    # Load model

    model = None

    if use_apu:
        model = lynxiInfer(opt.weights, deviceId=0)
    else:
        model = onnxInfer(opt.weights)
        
    # testing dataset
    testset_folder = Path(opt.dataset_folder)
    testset_list = testset_folder.parent / "wider_val.txt"

    with open(testset_list, 'r') as fr:
        test_dataset = fr.read().split()

    for img_name in tqdm(test_dataset):
        image_path = str(testset_folder / img_name)

        img0 = cv2.imread(image_path)  # BGR
        if img0 is None:
            print(f'ignore : {image_path}')
            continue

        boxes, landmarks = detect(model, img0, input_height=opt.imgsize[0], input_width=opt.imgsize[1],use_apu=use_apu, threshold=opt.conf_thres, nms_th=opt.iou_thres)
        #--------------------------------------------------------------------
        save_name = os.path.join(opt.save_folder, img_name[:-4] + ".txt")
        dirname = os.path.dirname(save_name)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)

        with open(save_name, "w") as fd:
            file_name = os.path.basename(save_name)[:-4] + "\n"            
            bboxs_num = str(len(boxes)) + "\n"
            fd.write(file_name)
            fd.write(bboxs_num)
            for box in boxes:
                x = int(box[0])
                y = int(box[1])
                w = int(box[2]) - int(box[0])
                h = int(box[3]) - int(box[1])
                fd.write('%d %d %d %d %.03f' % (x, y, w, h, box[4] if box[4] <= 1 else 1) + '\n')
    print('done.')
