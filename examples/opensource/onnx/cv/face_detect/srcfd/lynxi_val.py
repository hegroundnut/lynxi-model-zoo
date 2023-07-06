import argparse
from pathlib import Path

import os
import sys
import cv2
import numpy as np
from tqdm import tqdm

from utils import preprocess, postprocess

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, onnxInfer


def detect(model, img, imgsz, mean, variance, conf_thresh=0.5, nms_thresh=0.5, use_lynxi=False):

    imgs, scale = preprocess(img, imgsz)

    if not use_lynxi:
        imgs = (imgs.astype(np.float32) - np.array(mean, dtype=np.float32)) / np.array(variance, dtype=np.float32)
        imgs = imgs.transpose(0, 3, 1, 2)
        
    # Inference
    outputs = model(imgs)

    det, kpss = postprocess(outputs, imgsz, scale, conf_thresh, nms_thresh)

    return det, kpss

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='./scrfd.onnx', help='model.onnx')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640, 640], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[127.5], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[128.0], help='norm std')
    parser.add_argument('--conf_thresh', type=float, default=0.02, help='object confidence threshold')
    parser.add_argument('--nms_thresh', type=float, default=0.5, help='IOU threshold for NMS')
    parser.add_argument('--save_folder', default='./widerface_txt/', type=str, help='Dir to save txt results')
    parser.add_argument('--dataset_folder', default='./WIDER_val/', type=str, help='dataset path')
    opt = parser.parse_args()
    print(opt)

    use_lynxi = 'Net_0' in str(opt.model_path)
    # Load model
    if use_lynxi:
        model = lynxiInfer(opt.model_path, deviceId=0)
    else:
        model = onnxInfer(opt.model_path)         

    # testing dataset
    testset_folder = Path(opt.dataset_folder)
    testset_list = testset_folder / "wider_val.txt"

    with open(testset_list, 'r') as fr:
        test_dataset = fr.read().split()

    for img_name in tqdm(test_dataset):
        image_path = str(testset_folder / "images" / img_name)

        img = cv2.imread(image_path)  # BGR
        if img is None:
            print(f'ignore : {image_path}')
            continue

        boxes, kpss = detect(model, img, opt.imgsz, opt.mean, opt.variance, opt.conf_thresh, opt.nms_thresh, use_lynxi=use_lynxi)
        
        #--------------------------------------------------------------------
        save_name = os.path.join(opt.save_folder, img_name[:-4] + ".txt")
        dirname = os.path.dirname(save_name)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)

        with open(save_name, "w") as fw:
            file_name = os.path.basename(save_name)[:-4] + "\n"            
            bboxs_num = str(len(boxes)) + "\n"
            fw.write(file_name)
            fw.write(bboxs_num)
            for box in boxes:
                x1, y1, x2, y2 = int(box[0] + 0.5), int(box[1] + 0.5), int(box[2] + 0.5), int(box[3] + 0.5)
                conf = box[4] if box[4] <= 1 else 1
                fw.write('%d %d %d %d %.03f' % (x1, y1, x2 - x1, y2 - y1, conf) + '\n')
    
    print('done.')
