"""
以下代码的参考来源：https://github.com/deepinsight/insightface/tree/master/detection/scrfd/tools/scrfd.py 
"""

import cv2
import numpy as np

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

def nms(dets, nms_thresh):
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

        inds = np.where(ovr <= nms_thresh)[0]
        order = order[inds + 1]

    return keep

def preprocess(img, imgsz):
    img_ratio = float(img.shape[0]) / img.shape[1]
    ratio = float(imgsz[0]) / imgsz[1]
    if img_ratio > ratio:
        new_height = imgsz[0]
        new_width = int(new_height / img_ratio)
    else:
        new_width = imgsz[1]
        new_height = int(new_width * img_ratio)
    scale = float(new_height) / img.shape[0]
    out = np.zeros((imgsz[0], imgsz[1], 3), dtype=np.uint8)
    out[:new_height, :new_width, :] = cv2.resize(img, (new_width, new_height))
    out = out[:, :, ::-1][None] # BGR -> RGB, HWC -> NHWC
    return out, scale

def postprocess(outputs, imgsz, scale, conf_thresh, nms_thresh):
    use_kps = False
    num_anchors = 1
    feat_stride_fpn = [8, 16, 32]

    if len(outputs) == 6:
        num_anchors = 2
    elif len(outputs) == 9:
        num_anchors = 2
        use_kps = True
    elif len(outputs) == 10:
        feat_stride_fpn = [8, 16, 32, 64, 128]
    elif len(outputs) == 15:
        feat_stride_fpn = [8, 16, 32, 64, 128]
        use_kps = True

    scores_list = []
    bboxes_list = []
    kpss_list = []

    for idx, stride in enumerate(feat_stride_fpn):
        # If model support batch dim, take first output
        fmc = len(feat_stride_fpn)

        scores = outputs[idx][0]
        bbox_preds = outputs[idx + fmc][0]
        bbox_preds = bbox_preds * stride
        if use_kps:
            kps_preds = outputs[idx + fmc * 2][0] * stride

        height = imgsz[0] // stride
        width = imgsz[1] // stride

        #solution-3:
        anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)

        anchor_centers = (anchor_centers * stride).reshape((-1, 2))
        if num_anchors > 1:
            anchor_centers = np.stack([anchor_centers]*num_anchors, axis=1).reshape((-1, 2))

        pos_inds = np.where(scores>=conf_thresh)[0]
        bboxes = distance2bbox(anchor_centers, bbox_preds)
        pos_scores = scores[pos_inds]
        pos_bboxes = bboxes[pos_inds]
        scores_list.append(pos_scores)
        bboxes_list.append(pos_bboxes)
        if use_kps:
            kpss = distance2kps(anchor_centers, kps_preds)
            kpss = kpss.reshape( (kpss.shape[0], -1, 2) )
            pos_kpss = kpss[pos_inds]
            kpss_list.append(pos_kpss)

    scores = np.vstack(scores_list)
    scores_ravel = scores.ravel()
    order = scores_ravel.argsort()[::-1]
    bboxes = np.vstack(bboxes_list) / scale
    if use_kps:
        kpss = np.vstack(kpss_list) / scale
    pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
    pre_det = pre_det[order, :]
    keep = nms(pre_det, nms_thresh)
    det = pre_det[keep, :]
    if use_kps:
        kpss = kpss[order,:,:]
        kpss = kpss[keep,:,:]
    else:
        kpss = None

    return det, kpss