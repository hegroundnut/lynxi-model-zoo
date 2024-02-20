# letterbox scale_coords clip_coords bbox_iou non_max_suppression copy from Pytorch-Yolov4, 
# you can find the source code at https://github.com/WongKinYiu/PyTorch_YOLOv4/blob/master/utils/general.py
# Thanks for the code.
import numpy as np
from pathlib import Path

import json
import cv2

import sys, os
from tqdm import tqdm
import argparse
import torch
import torchvision
import math
import time

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'OpenVINO-YOLOV4/'  # YOLOv4 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

import tensorflow as tf
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'          # 关闭tensorflow打印

from utils import get_boxes_and_inputs_pb, load_graph

PYTHON_COMMON_ROOT = FILE.parents[0].resolve().parents[5] / 'python'
# print(PYTHON_COMMON_ROOT)
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, auto_size=32):
    # Resize image to a 32-pixel-multiple rectangle https://github.com/ultralytics/yolov3/issues/232
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, auto_size), np.mod(dh, auto_size)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return img, ratio, (dw, dh)

def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords


def clip_coords(boxes, img_shape):
    # Clip bounding xyxy bounding boxes to image shape (height, width)
    boxes[:, 0].clamp_(0, img_shape[1])  # x1
    boxes[:, 1].clamp_(0, img_shape[0])  # y1
    boxes[:, 2].clamp_(0, img_shape[1])  # x2
    boxes[:, 3].clamp_(0, img_shape[0])  # y2

def bbox_iou(box1, box2, x1y1x2y2=True, GIoU=False, DIoU=False, CIoU=False, EIoU=False, ECIoU=False, eps=1e-9):
    # Returns the IoU of box1 to box2. box1 is 4, box2 is nx4
    box2 = box2.T

    # Get the coordinates of bounding boxes
    if x1y1x2y2:  # x1, y1, x2, y2 = box1
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[0], box1[1], box1[2], box1[3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[0], box2[1], box2[2], box2[3]
    else:  # transform from xywh to xyxy
        b1_x1, b1_x2 = box1[0] - box1[2] / 2, box1[0] + box1[2] / 2
        b1_y1, b1_y2 = box1[1] - box1[3] / 2, box1[1] + box1[3] / 2
        b2_x1, b2_x2 = box2[0] - box2[2] / 2, box2[0] + box2[2] / 2
        b2_y1, b2_y2 = box2[1] - box2[3] / 2, box2[1] + box2[3] / 2

    # Intersection area
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

    # Union Area
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps

    iou = inter / union
    if GIoU or DIoU or CIoU or EIoU or ECIoU:
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)  # convex (smallest enclosing box) width
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)  # convex height
        if CIoU or DIoU or EIoU or ECIoU:  # Distance or Complete IoU https://arxiv.org/abs/1911.08287v1
            c2 = cw ** 2 + ch ** 2 + eps  # convex diagonal squared
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                    (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4  # center distance squared
            if DIoU:
                return iou - rho2 / c2  # DIoU
            elif CIoU:  # https://github.com/Zzh-tju/DIoU-SSD-pytorch/blob/master/utils/box/box_utils.py#L47
                v = (4 / math.pi ** 2) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
                with torch.no_grad():
                    alpha = v / ((1 + eps) - iou + v)
                return iou - (rho2 / c2 + v * alpha)  # CIoU
            elif EIoU: # Efficient IoU https://arxiv.org/abs/2101.08158
                rho3 = (w1-w2) **2
                c3 = cw ** 2 + eps
                rho4 = (h1-h2) **2
                c4 = ch ** 2 + eps
                return iou - rho2 / c2 - rho3 / c3 - rho4 / c4  # EIoU
            elif ECIoU:
                v = (4 / math.pi ** 2) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
                with torch.no_grad():
                    alpha = v / ((1 + eps) - iou + v)
                rho3 = (w1-w2) **2
                c3 = cw ** 2 + eps
                rho4 = (h1-h2) **2
                c4 = ch ** 2 + eps
                return iou - v * alpha - rho2 / c2 - rho3 / c3 - rho4 / c4  # ECIoU
        else:  # GIoU https://arxiv.org/pdf/1902.09630.pdf
            c_area = cw * ch + eps  # convex area
            return iou - (c_area - union) / c_area  # GIoU
    else:
        return iou  # IoU

def non_max_suppression(prediction, conf_thres=0.1, iou_thres=0.6, agnostic=False, use_x7=False):
    """Performs Non-Maximum Suppression (NMS) on inference results
    Returns:
         detections with shape: nx6 (x1, y1, x2, y2, conf, cls)
    """

    nc = prediction[0].shape[1] - 5  # number of classes
    xc = prediction[..., 4] > conf_thres  # candidates

    # Settings
    min_wh, max_wh = 2, 4096  # (pixels) minimum and maximum box width and height
    max_det = 300  # maximum number of detections per image
    time_limit = 10.0  # seconds to quit after
    multi_label = nc > 1  # multiple labels per box (adds 0.5ms/img)

    t = time.time()
    output = [torch.zeros(0, 6)] * prediction.shape[0]
    for xi, x in enumerate(prediction):  # image index, image inference
        x = x[xc[xi]]  # confidence

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        index = 6 if use_x7 else 5
        x[:, index:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        box = x[:, :4]

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label and not use_x7:
            i, j = (x[:, 5:] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, j + 5, None], j[:, None].float()), 1)
        else:  # best class only
            if use_x7:
                conf = x[:, 6:7]
                j    = x[:, 5:6]
            else:
                conf, j = x[:, 5:].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]

        # If none remain process next image
        n = x.shape[0]  # number of boxes
        if not n:
            continue

        # Sort by confidence
        # x = x[x[:, 4].argsort(descending=True)]

        # Batched NMS
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = torchvision.ops.nms(boxes, scores, iou_thres)
        if i.shape[0] > max_det:  # limit detections
            i = i[:max_det]

        output[xi] = x[i]
        if (time.time() - t) > time_limit:
            break  # time limit exceeded

    return output

def coco80_to_coco91_class():  # converts 80-index (val2014) to 91-index (paper)
    # https://tech.amikelive.com/node-718/what-object-categories-labels-are-in-coco-dataset/
    # a = np.loadtxt('data/coco.names', dtype='str', delimiter='\n')
    # b = np.loadtxt('data/coco_paper.names', dtype='str', delimiter='\n')
    # x1 = [list(a[i] == b).index(True) + 1 for i in range(80)]  # darknet to coco
    # x2 = [list(b[i] == a).index(True) if any(b[i] == a) else None for i in range(91)]  # coco to darknet
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
         35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
         64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
    return x

def save_one_json(predn, jdict, path, class_map):
    # Save one JSON result {"image_id": 42, "category_id": 18, "bbox": [258.15, 41.29, 348.26, 243.78], "score": 0.236}
    image_id = int(path.stem) if path.stem.isnumeric() else path.stem
    for p in predn.tolist():
        jdict.append({'image_id': image_id,
                      'category_id': class_map[int(p[5])],
                      'bbox': [round(x, 3) for x in p[:4]],
                      'score': round(p[4], 5)})

def getmap(pred_json, jdict, anno_json, imgIds):
    print(f'\nEvaluating pycocotools mAP... saving {pred_json}...')
    with open(pred_json, 'w') as f:
        json.dump(jdict, f)

    print('pred json dump done')
    try:  # https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocoEvalDemo.ipynb
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        
        anno = COCO(anno_json)  # init annotations api
        pred = anno.loadRes(pred_json)  # init predictions api
        eval = COCOeval(anno, pred, 'bbox')
        eval.params.imgIds = imgIds  # image IDs to evaluate
        eval.evaluate()
        eval.accumulate()
        eval.summarize()
        map, map50 = eval.stats[:2]  # update results (mAP@0.5:0.95, mAP@0.5)
        print('map: ', map, 'map50: ', map50)
        return map, map50
    except Exception as e:
        print(f'pycocotools unable to run: {e}')


def detect(
    image_list=None,
    model=None,
    target_h=416,
    target_w=416,
    score_th=0.01,
    nms_th=0.6,
    pre_json_name=None,
    anno_json=None,
    use_apu=False,
    use_x7=False,
):
    image_ids=[]
    jdict = []
    class_map = coco80_to_coco91_class()

    if not use_apu:
        boxes, inputs = get_boxes_and_inputs_pb(model)

        sess = tf.compat.v1.Session(graph=model)

    loop_count = 0

    for image_name in tqdm(image_list):
        # print(image_name)
        im = cv2.imread(image_name)
        im0_uint8, ratio, (dw, dh) = letterbox(im, (target_h, target_w), auto=False)
        im0_uint8 = im0_uint8[:, :, ::-1]   # bgr2rgb
        im0_uint8 = im0_uint8[None]

        if use_apu:
            preds = model(im0_uint8)[0]
            if use_x7:
                idx = np.ascontiguousarray(preds[:, :, 5:6])
                idx.dtype = np.uint16
                preds[:, :, 5:6] = idx.astype("float16")
            outputs = torch.from_numpy(preds).float()

        else:
            im0 = im0_uint8.astype(np.float32)
            detected_boxes = sess.run(
                boxes, feed_dict={inputs: im0})
            outputs = torch.from_numpy(detected_boxes)
        
        bbox = non_max_suppression(outputs, score_th, nms_th, use_x7=use_x7)
        for det in bbox:
            det[:, :4] = scale_coords((target_h, target_w), det[:, :4], im.shape).round()

            # print(bbox.shape)
            image_ids.append(int(Path(image_name).stem))

            loop_count += 1
            # xyxy -> xywh
            det[:, 2:4] = det[:, 2:4] - det[:, :2]
            save_one_json(det, jdict, Path(image_name), class_map)

    # all image detect done
    map, map50 = getmap(pre_json_name, jdict, anno_json, image_ids)

def parser_args():
    parser = argparse.ArgumentParser(description='yolov4 coco val')
    parser.add_argument('--model', type=str, help='model path')
    parser.add_argument('--dataset', type=str, help='coco datasets path', default='./datasets/coco/')
    parser.add_argument('--imgsz', type=int, nargs='+', default=[608, 608], help='infer image size')
    parser.add_argument('--mode', type=str, help='preset to use', default='coco')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parser_args()

    dataset_root = Path(args.dataset)
    annajson = dataset_root / 'annotations/instances_val2017.json'

    coco_val_txt = 'val2017.txt'

    model = None
    name_model = None
    use_apu = False
    use_x7 = 'x7' in args.model
    if 'Net_0' in args.model:
        model = lynxiInfer(args.model, cover_type=not use_x7)
        use_apu = True
        name_model = str(Path(args.model).parent.stem).split('_')[0] + '_apu'
        if 'quant' in args.model:
            name_model += '_quant'
        if 'x7' in args.model:
            name_model += '_x7'
    elif '.weights' in args.model or '.pb' in args.model:
        weight = args.model.replace('.weights', '.pb')
        if not Path(weight).exists():
            print('You should use lynxi_model_build.py to general tensorflow pb model first.')
            exit(-1)

        model = load_graph(weight)
        name_model = str(Path(args.model).stem) + '_tensorflow'

    save_name = name_model + '_predict.json'

    images_list = []
    with open(str(dataset_root / coco_val_txt)) as f:
        lines = f.readlines()
        for line in lines:
            image_path = dataset_root / line.strip()
            if image_path.is_file() and image_path.exists():
                images_list.append(str(image_path))
    
    print('num images: ', len(images_list))

    pre_json_name_apu = Path('./result') / save_name
    pre_json_name_apu.parent.mkdir(parents=True, exist_ok=True)
    images_list = sorted(images_list)

    # param
    score_th = 0.001
    nms_th   = 0.6

    print('start apu coco map val:')

    detect(
        image_list=images_list,
        model=model,
        target_h=args.imgsz[0],
        target_w=args.imgsz[1],
        score_th=score_th,
        nms_th=nms_th,
        pre_json_name=str(pre_json_name_apu),
        anno_json=str(annajson),
        use_apu=use_apu,
        use_x7=use_x7
    )

    print('model:{} {}x{}, score_th: {}, nms: {}'.format(name_model, args.imgsz[1], args.imgsz[0], score_th, nms_th))
