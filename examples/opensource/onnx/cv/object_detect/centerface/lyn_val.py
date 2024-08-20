# -*- coding: utf-8 -*-

from __future__ import division
import numpy as np
import os
import cv2
import sys

from tqdm import tqdm
import argparse

from pathlib import Path

import onnx
import onnxruntime
onnxruntime.set_default_logger_severity(3)
import torch
import torchvision

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
# print(PYTHON_COMMON_ROOT)
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, onnxInfer

from lynxi_model_build import dynamicize_shapes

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
    resized_img = resized_img[:, :, ::-1]   # BGR2RGB
    det_img = np.zeros( (input_size[1], input_size[0], 3), dtype=np.uint8 )
    det_img[:new_height, :new_width, :] = resized_img
    det_img = det_img[np.newaxis, :, :, :]
    return det_img, det_scale

def transform(img):
    h, w = img.shape[:2]
    img_h_new, img_w_new = int(np.ceil(h / 32) * 32), int(np.ceil(w / 32) * 32)
    scale_h, scale_w = img_h_new / h, img_w_new / w
    det_img = cv2.resize(img, (img_w_new, img_h_new))
    det_img = det_img[:, :, ::-1]   # BGR2RGB
    det_img = det_img[np.newaxis, :, :, :]
    return det_img, (scale_w, scale_h)

def postprocess(heatmap, lms, offset, scale, threshold, img_shape, ratio, use_landmarks=True, nms_thre=0.3):
    if use_landmarks:
        dets, lms = decode(heatmap, scale, offset, lms, img_shape, threshold=threshold, nms_thre=nms_thre)
    else:
        dets = decode(heatmap, scale, offset, None, img_shape, threshold=threshold, nms_thre=nms_thre)
    if len(dets) > 0:
        dets[:, 0:4:2], dets[:, 1:4:2] = dets[:, 0:4:2] / ratio[0], dets[:, 1:4:2] / ratio[1]
        if use_landmarks:
            lms[:, 0:10:2], lms[:, 1:10:2] = lms[:, 0:10:2] / ratio[0], lms[:, 1:10:2] / ratio[1]
    else:
        dets = np.empty(shape=[0, 5], dtype=np.float32)
        if use_landmarks:
            lms = np.empty(shape=[0, 10], dtype=np.float32)
    if use_landmarks:
        return dets, lms
    else:
        return dets

def decode(heatmap, scale, offset, landmark, size, threshold=0.1, nms_thre=0.3, use_landmarks=True):
    heatmap = torch.from_numpy(heatmap)
    scale = torch.from_numpy(scale)
    offset = torch.from_numpy(offset)
    landmark = torch.from_numpy(landmark)

    xc = torch.where(heatmap[:, 0, ...] > threshold)

    if len(xc[0]) == 0:
        return [], []
    output = [torch.zeros(0, 5)] * heatmap.shape[0]
    for xi, (x, bbox_scale, bbox_offset, ld) in enumerate(zip(heatmap, scale, offset, landmark)):
        s = x[:, xc[1], xc[2]].flatten()   # score
        bbox_scale = bbox_scale[:, xc[1], xc[2]].exp() * 4
        bbox_offset = bbox_offset[:, xc[1], xc[2]]
        ld = ld[:, xc[1], xc[2]]

        x1 = (xc[2] + bbox_offset[1, ...] + 0.5) * 4 - bbox_scale[1, ...] / 2
        y1 = (xc[1] + bbox_offset[0, ...] + 0.5) * 4 - bbox_scale[0, ...] / 2
        x2 = x1 + bbox_scale[1, ...]
        y2 = y1 + bbox_scale[0, ...]

        x1 = x1.clip(0, size[1])
        y1 = y1.clip(0, size[0])
        x2 = x2.clip(0, size[1])
        y2 = y2.clip(0, size[0])

        lds_x = ld[1::2, ...] *  bbox_scale[1, ...] + x1
        lds_y = ld[::2, ...]  *  bbox_scale[0, ...] + y1

        boxes = torch.stack([x1, y1, x2, y2], dim=1)
        lds = torch.cat([lds_x, lds_y], 1).reshape(-1, lds_x.shape[-1]).permute(1, 0)

        keep = torchvision.ops.nms(boxes, s, nms_thre)
        boxes = boxes[keep, :]

        output[xi] = torch.cat([boxes, s[keep].reshape(-1, 1)], dim=1)
        lds = lds[keep, :]

    output = output[0].detach().numpy()
    return output, lds.detach().numpy()

def detect(model, img, input_height=640, input_width=640, threshold=0.5, nms_th=0.3, use_apu=False, mean=0.0, std=1.0, dynamic_shape=False):
    if not use_apu and dynamic_shape:
        input, det_scale = transform(img)
    else:
        input, det_scale = preprocess(img, [input_width, input_height])

    if not use_apu:
        input = input.astype(np.float32)
        input = (input - mean) / std
        input = input.transpose(0, 3, 1, 2)
        input_height, input_width = input.shape[2:]

    heatmap, scale, offset, lms = model(input)
    use_kps = True

    if not isinstance(det_scale, (list, tuple)):
        det_scale = (det_scale, det_scale)

    dets, landmarks = postprocess(heatmap, lms, offset, scale, threshold, (input_height, input_width), det_scale, use_landmarks=use_kps, nms_thre=nms_th)

    return dets, landmarks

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
                pp = (int(landmark[2*l]), int(landmark[2*l+1]))
                cv2.circle(im, (pp[0], pp[1]), 1, color, 2)
    filename = './test_img_apu.jpg'
    cv2.imwrite(filename, im)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='runs/train/exp5/weights/last.pt', help='model.pt path(s)')
    parser.add_argument('--imgsize', nargs='+', type=int, default=[640, 640], help='inference size (h, w)')
    parser.add_argument('--conf-thres', type=float, default=0.02, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.5, help='IOU threshold for NMS')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--save_folder', default='./widerface_evaluate/widerface_txt/', type=str, help='Dir to save txt results')
    parser.add_argument('--dataset_folder', default='../WiderFace/val/images/', type=str, help='dataset path')
    opt = parser.parse_args()
    print(opt)

    use_apu = 'Net_0' in str(opt.weights)
    # Load model

    model = None

    if use_apu:
        model = lynxiInfer(opt.weights, deviceId=0)
    else:
        # conver to dynamic shape
        static_model = onnx.load(opt.weights)
        dyn_model = dynamicize_shapes(static_model)

        model = onnxInfer(dyn_model.SerializeToString())
        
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

        # 如果需要测试出官方git给出的精度，在detect中设置dynamic_shape=True
        # 目前测试是基于固定输入640x640下测试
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
