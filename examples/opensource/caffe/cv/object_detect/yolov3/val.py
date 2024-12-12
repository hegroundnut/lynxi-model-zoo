import numpy as np
from pathlib import Path

import json
import cv2

import sys, os
from tqdm import tqdm
import argparse

from utils import img_prepare, rects_prepare

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
# print(PYTHON_COMMON_ROOT)
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, DarknetInfer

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
                      'category_id': class_map[int(p[4])],
                      'bbox': [round(x, 3) for x in p[:4]],
                      'score': round(p[5], 5)})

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


def postprocess(outtensor : list, imshape : tuple, inp_dim : int, threshold : float, iou_threshold : float, use_fast : bool) -> np.array:

    preds = rects_prepare(outtensor, inp_dim=inp_dim, use_caffe=False, confidence=threshold, nms_threshold=iou_threshold, use_fast=use_fast)

    scaling_factor = min(inp_dim / imshape[0], inp_dim / imshape[1])

    preds[:, [0, 2]] -= (inp_dim - scaling_factor * imshape[1]) / 2
    preds[:, [1, 3]] -= (inp_dim - scaling_factor * imshape[0]) / 2
    preds[:, 0:4] /= scaling_factor

    preds[:, [0, 2]] = np.clip(preds[:, [0, 2]], a_min=0, a_max=imshape[1])
    preds[:, [1, 3]] = np.clip(preds[:, [1, 3]], a_min=0, a_max=imshape[0])

    # xyxy2xywh
    preds[:, 2:4] -= preds[:, 0:2]

    # print(preds[:, 4])
    return preds    # [x, y, w, h, class_id, score]

def detect(
    image_list=None,
    model=None,
    target_h=416,
    target_w=416,
    score_th=0.01,
    nms_th=0.6,
    pre_json_name=None,
    anno_json=None,
    resize_pad=False,
    use_apu=False,
    use_fast=False,
):
    image_ids=[]
    jdict = []
    class_map = coco80_to_coco91_class()

    for image_name in tqdm(image_list):
        # print(image_name)
        im = cv2.imread(image_name)
        if resize_pad:
            im0, im0_uint8 = img_prepare(im, (target_w, target_h))
        else:
            im0_uint8 = cv2.resize(im, (target_w, target_h), interpolation = cv2.INTER_CUBIC)
            im0_uint8 = im0_uint8[:, :, ::-1]
            im0 = im0_uint8.transpose([2,0,1]) / 255.0

        if use_apu:
            im0_uint8 = im0_uint8[None]
            outputs = model(im0_uint8)

        else:
            im0 = im0[None]
            outputs = model(im0)
        
        bbox = postprocess(outputs, im.shape, target_w, score_th, nms_th, use_fast)

        # print(bbox.shape)
        image_ids.append(int(Path(image_name).stem))
        save_one_json(bbox, jdict, Path(image_name), class_map)

    # all image detect done
    map, map50 = getmap(pre_json_name, jdict, anno_json, image_ids)

def parser_args():
    parser = argparse.ArgumentParser(description='yolov2 coco val')
    parser.add_argument('--model', type=str, help='model path')
    parser.add_argument('--dataset', type=str, help='coco datasets path')
    parser.add_argument('--imgsz', type=int, nargs='+', default=[608, 608], help='infer image size')
    parser.add_argument('--mode', type=str, help='preset to use', default='coco')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parser_args()

    dataset_root = Path(args.dataset)
    annajson = dataset_root / 'annotations/instances_val2017.json'

    dataset_root = ROOT.resolve().parents[5] / 'dataset/COCO/coco'
    coco_val_txt = 'val2017.txt'

    annajson = dataset_root / 'annotations/instances_val2017.json'

    model = None
    name_model = None
    use_apu = False
    use_sigmoid = False
    if 'Net_0' in args.model:
        model = lynxiInfer(args.model)
        use_apu = True
        name_model = str(Path(args.model).parent.stem).split('_')[0] + '_apu'
        if 'quant' in args.model:
            name_model += '_quant'
    elif 'cfg' in args.model:
        weight = args.model.replace('cfg', 'weights')
        model = DarknetInfer(args.model, weight)
        name_model = str(Path(args.model).stem) + '_darknet'
        use_sigmoid = True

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
    score_th = 0.01
    nms_th   = 0.5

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
        resize_pad=True,
        use_apu=use_apu,
        use_fast=not use_sigmoid,
    )

    print('model:{} {}x{}, score_th: {}, nms: {}'.format(name_model, args.imgsz[1], args.imgsz[0], score_th, nms_th))
