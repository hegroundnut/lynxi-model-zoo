import math
import numpy as np
import cv2
import numbers

import argparse
from tqdm import tqdm

from pathlib import Path
import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, onnxInfer

def image_process(image_path, imgsz=[192, 256]):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (imgsz[1], imgsz[0]))
    
    image = img[np.newaxis,:,:,:]

    return image

def infer_image(model, img_path, use_norm=False, imgsz=[192, 256]):
    img = image_process(img_path, imgsz)
    if use_norm:
        img = img.astype(np.float32)
        img = (img - np.array([123.68, 116.28, 103.5])) / 57.375
        img = img.transpose((0, 3, 1, 2))
        img = img.astype(np.float32)

    pred = model(img)
    pred = np.squeeze(pred)

    prob = np.zeros_like(pred)
    prob[pred >= 0.5] = 1

    return prob.astype(np.int32)

def infer_dataset(model, datasets_root, imgsz=[192, 256], use_norm=False):

    list_val = np.loadtxt(datasets_root + '/test_list.txt', str, delimiter='\t')
    
    count_TOP1 = 0
    
    for i in tqdm(range(list_val.shape[0])):
        img_path = str(Path(datasets_root) / list_val[i][0])
        prob = infer_image(model, img_path, use_norm=use_norm, imgsz=imgsz)

        label = np.array(list_val[i][1].split(',')).astype(np.int32)
        
        is_error = False
        if len(label) == len(prob):
            is_error = True if np.count_nonzero(label - prob) != 0 else False
        else:
            is_error = True 

        if is_error == False:
            count_TOP1 = count_TOP1 + 1
          
    top1 = float(count_TOP1) / float(list_val.shape[0])
    
    return top1

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--dataset', type=str, default='./datasets/VeRi', help='test dataset')
    parser.add_argument('--imgsz', type=int, nargs='+', default=[192, 256], help='resize')
    parser.add_argument('--device', type=int, default=0, help='apu id')
    opt = parser.parse_args()
    return opt

if __name__ == '__main__':
    opt = parse_opt()
    use_apu = True if 'Net_0' in opt.model else False
    use_norm = False
    model_name = None
    model = None
    if use_apu:
        model = lynxiInfer(opt.model)
        model_name = str(Path(opt.model).parents[0].stem)
    else:
        model = onnxInfer(opt.model)
        use_norm = True
        model_name = str(Path(opt.model).stem)

    top1 = infer_dataset(model, opt.dataset, imgsz=opt.imgsz, use_norm=use_norm)
    print("{} top1: {}".format(model_name, top1))
    
