import numpy as np
from pathlib import Path

import json
import cv2

import sys, os
from tqdm import tqdm
import argparse

from lyn_detect import get_candidate_objects

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # root directory
PYTHON_COMMON_ROOT = ROOT.resolve().parents[5] / 'python'
# print(PYTHON_COMMON_ROOT)
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, CaffeInfer, DarknetInfer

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

def post_apu(outtensor : np.array, imshape : tuple, inputshape : tuple, threshold : float, iou_threshold : float, use_sigmoid : bool=False) -> np.array:

    results = get_candidate_objects(outtensor[0][0], inputshape, threshold=threshold, iou_threshold=iou_threshold, mode='coco', use_sigmoid=use_sigmoid)
    results = np.array(results)

    scaling_factor = min(inputshape[0] / imshape[0], inputshape[1] / imshape[1])

    bbox = np.zeros_like(results)

    if (bbox.shape[0] != 0):
        # xmin ymin xmax ymax
        bbox[:, [0, 1]] = results[:, [1, 2]] - results[:, [3, 4]] // 2
        bbox[:, [2, 3]] = results[:, [1, 2]] + results[:, [3, 4]] // 2

        bbox[:, [0, 2]] -= (inputshape[1] - scaling_factor * imshape[1]) / 2
        bbox[:, [1, 3]] -= (inputshape[0] - scaling_factor * imshape[0]) / 2
        bbox[:, :4] /= scaling_factor

        bbox[:, 2:4] = bbox[:, 2:4] - bbox[:, :2]

        bbox[:, 4] = results[:, 5]
        bbox[:, 5] = results[:, 0]

    return bbox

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
    use_sigmoid=False,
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
            outputs = model(im0_uint8)
        else:
            im0 = im0[None]
            outputs = model(im0)

        bbox = post_apu(outputs, im.shape, (target_h, target_w), score_th, nms_th, use_sigmoid=use_sigmoid)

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
    elif Path(args.model).is_file():
        weight = args.model.replace('prototxt', 'caffemodel')
        if args.imgsz[0] != 608:    # 416输入时，使用临时修改生成的prototxt
            args.model = args.model.replace('.prototxt', '_416.prototxt')

        model = CaffeInfer(args.model, weight)
        name_model = str(Path(args.model).stem) + '_caffe'
    else:
        proto = args.model + '.prototxt'
        weight = args.model + '.caffemodel'
        model = CaffeInfer(proto, weight)
        name_model = str(Path(args.model).stem) + '_caffe'

    save_name = f'{name_model}_{args.imgsz[0]}x{args.imgsz[1]}_predict.json'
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
        use_sigmoid=use_sigmoid,
    )

    print('model:{} {}x{}, score_th: {}, nms: {}'.format(name_model, args.imgsz[1], args.imgsz[0], score_th, nms_th))
