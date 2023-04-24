""" YOLO detection demo in Caffe """
from __future__ import print_function, division

import argparse
from datetime import datetime

import numpy as np

import cv2
from pathlib import Path
import sys

import time

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
# print(PYTHON_COMMON_ROOT)
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, CaffeInfer, DarknetInfer

PRESETS = {
    'coco': { 'classes': [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"
    ], 'anchors': [[0.57273, 1.87446, 3.33843, 7.88282, 9.77052],
                   [0.677385, 2.06253, 5.47434, 3.52778, 9.16828]]
    },
    'voc': { 'classes': [
        "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
        "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
        "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"],
        'anchors':  [[1.08, 3.42, 6.63, 9.42, 16.62],
                    [1.19, 4.41, 11.38, 5.11, 10.52]]
    },
    'darknet': { 'classes': [], 'anchors': []}
}

def logistic(val):
    """ compute the logistic activation """
    return 1.0 / (1.0 + np.exp(-val))


def softmax(val, axis=-1):
    """ compute the softmax of the given tensor, normalizing on axis """
    exp = np.exp(val - np.amax(val, axis=axis, keepdims=True))
    return exp / np.sum(exp, axis=axis, keepdims=True)


def get_boxes_v2(output, img_size, anchors, use_sigmoid=False):
    """ extract bounding boxes from the last layer (Darknet v2) """
    bias_w, bias_h = anchors

    w_img, h_img = img_size[1], img_size[0]
    grid_w, grid_h, num_boxes = output.shape[:3]

    # tweak: add a 0.5 offset to improve localization accuracy
    offset_x = \
        np.tile(np.arange(grid_w)[:, np.newaxis], (grid_h, 1, num_boxes)) #- 0.5
    offset_y = np.transpose(offset_x, (1, 0, 2))

    boxes = output.copy()
    if use_sigmoid:
        boxes[:, :, :, 0] = (offset_x + logistic(boxes[:, :, :, 0])) / grid_w
        boxes[:, :, :, 1] = (offset_y + logistic(boxes[:, :, :, 1])) / grid_h
        boxes[:, :, :, 2] = np.exp(boxes[:, :, :, 2]) * bias_w / grid_w
        boxes[:, :, :, 3] = np.exp(boxes[:, :, :, 3]) * bias_h / grid_h

    else:
        boxes[:, :, :, 0] = (offset_x + boxes[:, :, :, 0]) / grid_w
        boxes[:, :, :, 1] = (offset_y + boxes[:, :, :, 1]) / grid_h
        boxes[:, :, :, 2] = boxes[:, :, :, 2] * bias_w / grid_w
        boxes[:, :, :, 3] = boxes[:, :, :, 3] * bias_h / grid_h

    boxes[:, :, :, [0, 2]] *= w_img
    boxes[:, :, :, [1, 3]] *= h_img

    return boxes

def parse_yolo_output_v2(output, img_size, num_classes, anchors, use_sigmoid=False):
    """ convert the output of the last convolutional layer (Darknet v2) """
    n_coord_box = 4

    # add sigmoid in model, so postprocess skip sigmoid, use_sigmoid=False
    if not use_sigmoid:


        # for each box: coordinates, probs scale, class probs
        num_boxes = output.shape[0]
        # [5, 13*13, 85] -> [5, 85, 13, 13] -> [13, 13, 5, 85]
        # output = output.reshape((num_boxes, -1, output.shape[1], output.shape[2]))\
        #          .transpose((2, 3, 0, 1))

        grid = int(output.shape[1]**0.5)
        output = output.reshape((num_boxes, grid, grid, output.shape[2])).transpose((1, 2, 0, 3))

        # probs = logistic(output[:, :, :, 4:5]) * softmax(output[:, :, :, 5:], axis=3)

        probs = output[:, :, :, 4:5] * output[:, :, :, 5:]

    else:
    # postprocess should add sigmoid, so use_sigmoid=True
        # output: [425, 13, 13] -> [5, 85, 13, 13] -> [13, 13, 5, 85]
        grid_h, grid_w = output.shape[1:]
        perbox_pred = n_coord_box + 1 + num_classes
        output = output.reshape((-1, perbox_pred, grid_h, grid_w)).transpose((2, 3, 0, 1))
        probs = logistic(output[:, :, :, 4:5]) * softmax(output[:, :, :, 5:], axis=3)

    boxes = get_boxes_v2(output[:, :, :, :4], img_size, anchors, use_sigmoid)

    return boxes, probs

def get_candidate_objects(output, img_size, mode, threshold=0.2, iou_threshold=0.4, use_sigmoid=False):
    """ convert network output to bounding box predictions """

    classes = PRESETS[mode]['classes']
    anchors = PRESETS[mode]['anchors']

    boxes, probs = parse_yolo_output_v2(output, img_size, len(classes), anchors, use_sigmoid)

    filter_mat_probs = (probs >= threshold)
    filter_mat_boxes = np.nonzero(filter_mat_probs)[0:3]
    boxes_filtered = boxes[filter_mat_boxes]
    probs_filtered = probs[filter_mat_probs]
    classes_num_filtered = np.argmax(probs, axis=3)[filter_mat_boxes]

    idx = np.argsort(probs_filtered)[::-1]
    boxes_filtered = boxes_filtered[idx]
    probs_filtered = probs_filtered[idx]
    classes_num_filtered = classes_num_filtered[idx]

    # too many detections - exit
    if len(boxes_filtered) > 1e3:
        print("Too many detections, maybe an error? : {}".format(
            len(boxes_filtered)))
        return []

    probs_filtered = non_maxima_suppression(boxes_filtered, probs_filtered,
                                            classes_num_filtered, iou_threshold)

    filter_iou = (probs_filtered > 0.0)
    boxes_filtered = boxes_filtered[filter_iou]
    probs_filtered = probs_filtered[filter_iou]
    classes_num_filtered = classes_num_filtered[filter_iou]

    result = []
    for class_id, box, prob in zip(classes_num_filtered, boxes_filtered, probs_filtered):
        # result.append([classes[class_id], box[0], box[1], box[2], box[3], prob])
        result.append([class_id, box[0], box[1], box[2], box[3], prob])

    return result


def non_maxima_suppression(boxes, probs, classes_num, thr=0.2):
    """ greedily suppress low-scoring overlapped boxes """
    for i, box in enumerate(boxes):
        if probs[i] == 0:
            continue
        for j in range(i+1, len(boxes)):
            if iou(box, boxes[j]) > thr:
                probs[j] = 0.0

    return probs


def iou(box1, box2, denom="min"):
    """ compute intersection over union score """
    int_tb = min(box1[0]+0.5*box1[2], box2[0]+0.5*box2[2]) - \
             max(box1[0]-0.5*box1[2], box2[0]-0.5*box2[2])
    int_lr = min(box1[1]+0.5*box1[3], box2[1]+0.5*box2[3]) - \
             max(box1[1]-0.5*box1[3], box2[1]-0.5*box2[3])

    intersection = max(0.0, int_tb) * max(0.0, int_lr)
    area1, area2 = box1[2]*box1[3], box2[2]*box2[3]
    # control_area = min(area1, area2) if denom == "min"  \
    #                else area1 + area2 - intersection
    control_area = area1 + area2 - intersection

    return intersection / control_area


def draw_box(img, name, box, score):
    """ draw a single bounding box on the image """
    xmin, ymin, xmax, ymax = box

    box_tag = '{} : {:.2f}'.format(name, score)
    text_x, text_y = 5, 7

    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
    boxsize, _ = cv2.getTextSize(box_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (xmin, ymin-boxsize[1]-text_y),
                  (xmin+boxsize[0]+text_x, ymin), (0, 225, 0), -1)
    cv2.putText(img, box_tag, (xmin+text_x, ymin-text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def show_results(img, results):
    """ draw bounding boxes on the image """
    img_width, img_height = img.shape[1], img.shape[0]
    disp_console = True
    imshow = True

    for result in results:
        box_x, box_y, box_w, box_h = [int(v) for v in result[1:5]]
        if disp_console:
            print('    class : {}, [x,y,w,h]=[{:d},{:d},{:d},{:d}], Confidence = {}'.\
                format(result[0], box_x, box_y, box_w, box_h, str(result[5])))
        xmin, xmax = max(box_x-box_w//2, 0), min(box_x+box_w//2, img_width)
        ymin, ymax = max(box_y-box_h//2, 0), min(box_y+box_h//2, img_height)

        if imshow:
            draw_box(img, result[0], (xmin, ymin, xmax, ymax), result[5])
    cv2.imwrite("yolo_det_apu__.jpg", img)


def crop_max(img, shape):
    """ crop the largest dimension to avoid stretching """
    net_h, net_w = shape
    height, width = img.shape[:2]
    aratio = net_w / net_h

    if width > height * aratio:
        diff = int((width - height * aratio) / 2)
        return img[:, diff:-diff, :]
    else:
        diff = int((height - width / aratio) / 2)
        return img[diff:-diff, :, :]

def img_prepare(img, inp_dim):    
    img_w, img_h = img.shape[1], img.shape[0]
    w, h = inp_dim[0], inp_dim[1]
    new_w = int(img_w * min(w/img_w, h/img_h))
    new_h = int(img_h * min(w/img_w, h/img_h))
    resized_image = cv2.resize(img, (new_w,new_h), interpolation = cv2.INTER_CUBIC)
    
    canvas = np.full((inp_dim[1], inp_dim[0], 3), 128)

    canvas[(h-new_h)//2:(h-new_h)//2 + new_h,(w-new_w)//2:(w-new_w)//2 + new_w,  :] = resized_image

    canvas = canvas[:, :, ::-1]
    return canvas.transpose([2,0,1]) / 255.0, canvas.astype(np.uint8)

def detect(model, img_filename, mode="coco", use_apu=False, use_sigmoid=False, imgsz=[416, 416]):
    """ given a YOLO caffe model and an image, detect the objects in the image
    """
    input_shape = imgsz
    img = cv2.imread(img_filename)
    imshape = img.shape

    caffe_in, img_in = img_prepare(img, input_shape)

    if use_apu:
        input_ = img_in
    else:
        input_ = caffe_in
    if len(input_.shape) == 3:
        input_ = input_[None]  # expand for batch dim 

    t_start = datetime.now()
    output = model(input_)
    out = output[0]
    t_end = datetime.now()
    print('total time is {:.2f} milliseconds'.format((t_end-t_start).total_seconds()*1e3))

    start = time.time()
    results = get_candidate_objects(out[0], input_shape, mode, threshold=0.5, iou_threshold=0.5, use_sigmoid=use_sigmoid)
    end = time.time()

    scaling_factor = min(input_shape[0] / imshape[0], input_shape[1] / imshape[1])

    results = np.array(results)
    pred = np.zeros_like(results)

    # xminyminx xmaxymax
    pred[:, [1, 2]] = results[:, [1, 2]] - results[:, [3, 4]] // 2
    pred[:, [3, 4]] = results[:, [1, 2]] + results[:, [3, 4]] // 2

    pred[:, [1, 3]] -= (input_shape[1] - scaling_factor * imshape[1]) / 2
    pred[:, [2, 4]] -= (input_shape[0] - scaling_factor * imshape[0]) / 2
    pred[:, 1:5] /= scaling_factor

    # xyxy -> center_wh
    results[:, [3, 4]] = pred[:, [3, 4]] - pred[:, [1, 2]]
    results[:, [1, 2]] = pred[:, [1, 2]] + results[:, [3, 4]] // 2

    results = results.tolist()

    print("post use: {}".format(end - start))
    show_results(img, results)
        # cv2.waitKey()


def main():
    """ script entry point """
    parser = argparse.ArgumentParser(description='Caffe-YOLO detection test')
    parser.add_argument('--model', type=str, help='model prototxt')
    parser.add_argument('--weights', type=str, help='model weights')
    parser.add_argument('--image', type=str, help='input image')
    parser.add_argument('--imgsz', type=int, nargs='+', default=[416, 416], help='infer image size')
    parser.add_argument('--mode', type=str, help='preset to use', default='coco')
    args = parser.parse_args()

    model = None
    use_apu = False
    use_sigmoid = False
    if 'Net_0' in args.model:
        model = lynxiInfer(args.model)
        use_apu = True
    elif 'cfg' in args.model:
        weight = args.model.replace('cfg', 'weights')
        model = DarknetInfer(args.model, weight)
        use_sigmoid = True
    elif Path(args.model).is_file():
        weight = args.model.replace('prototxt', 'caffemodel')
        model = CaffeInfer(args.model, weight)
    else:
        proto = args.model + '.prototxt'
        weight = args.model + '.caffemodel'
        model = CaffeInfer(proto, weight)

    if args.mode not in PRESETS.keys():
        raise ValueError(" Preset not supported: {}".format(args.mode))

    detect(model, args.image, args.mode, use_apu, imgsz=args.imgsz, use_sigmoid=use_sigmoid)


if __name__ == '__main__':
    main()