from pathlib import Path
import argparse
import os
import time
from torch.utils.data import *
import torch
import numpy as np
from load_data import LPRDataLoader
from torch.autograd import Variable
from tqdm import tqdm

import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, CaffeInfer, pad_to_batch

chars = [
    u"京", u"沪", u"津", u"渝", u"冀", u"晋", u"蒙", u"辽", u"吉", u"黑", u"苏", u"浙", u"皖", u"闽", u"赣", u"鲁",
    u"豫", u"鄂", u"湘", u"粤", u"桂", u"琼", u"川", u"贵", u"云", u"藏", u"陕", u"甘", u"青", u"宁", u"新", u"0",
    u"1", u"2", u"3", u"4", u"5", u"6", u"7", u"8", u"9", u"A", u"B", u"C", u"D", u"E", u"F", u"G", u"H", u"J", u"K",
    u"L", u"M", u"N", u"P", u"Q", u"R", u"S", u"T", u"U", u"V", u"W", u"X", u"Y", u"Z", u"港", u"学", u"使", u"警",
    u"澳", u"挂", u"军", u"北", u"南", u"广", u"沈", u"兰", u"成", u"济", u"海", u"民", u"航", u"空"
]

def parser_args():
    parser = argparse.ArgumentParser(description='parameters to train net')
    parser.add_argument('--img_size', default=[160, 40], help='the image size')
    parser.add_argument('--test_img_dirs', default="./data/test", help='the test images path')
    parser.add_argument('--lpr_max_len', default=8, help='license plate number max length.')
    parser.add_argument('--batch_size', default=1, type=int, help='testing batch size.')
    parser.add_argument('--num_workers', default=8, type=int, help='Number of workers used in dataloading')
    parser.add_argument('--model', default='./weights/Final_LPRNet_model.pth', help='pretrained base model')
    parser.add_argument('--mean', nargs='+', type=float, default=[127.5], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[128.0], help='norm std')

    args = parser.parse_args()

    return args

def collate_fn(batch):
    imgs = []
    labels = []
    lengths = []
    for _, sample in enumerate(batch):
        img, label, length = sample
        imgs.append(torch.from_numpy(img))
        labels.extend(label)
        lengths.append(length)
    labels = np.asarray(labels).flatten().astype(np.float32)

    return (torch.stack(imgs, 0), torch.from_numpy(labels), lengths)

def get_targets_images(images, labels, lengths):
    start = 0
    targets = []
    for length in lengths:
        label = labels[start:start+length]
        targets.append(label)
        start += length
    targets = np.array([el.numpy() for el in targets])
    images = Variable(images).numpy()

    return targets, images

def val(args, infer_model):
    test_img_dirs = os.path.expanduser(args.test_img_dirs)
    datasets = LPRDataLoader(test_img_dirs.split(','), args.img_size, args.lpr_max_len)

    # TestNet = Net.eval()
    epoch_size = len(datasets) // args.batch_size
    print(epoch_size)
    batch_iterator = DataLoader(datasets, args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    Tp = 0
    Tn_1 = 0
    Tn_2 = 0
    t1 = time.time()
    for i, (images, labels, lengths) in enumerate(tqdm(batch_iterator)):
        # load
        targets, images = get_targets_images(images, labels, lengths)# images (1, 40, 160, 3)
        with torch.no_grad():
            if args.use_lynxi:
                tmp_in, valid_batch = pad_to_batch(images, args.batch_size)
                preds = infer_model(tmp_in)[0]
                preds = torch.from_numpy(preds[:valid_batch]).permute(0, 2, 1, 3) # (1, 20, 84, 1) -> (1, 84, 20, 1)
            else:
                img_in = images.astype('float32') 
                img_in[:, :, :, 0] = (img_in[:, :, :, 0] - args.mean[0]) / args.variance[0]
                img_in[:, :, :, 1] = (img_in[:, :, :, 1] - args.mean[1]) / args.variance[0]
                img_in[:, :, :, 2] = (img_in[:, :, :, 2] - args.mean[2]) / args.variance[0]
                img_in = np.transpose(img_in, (0, 3, 2, 1)) #(1, 3, 160, 40)
                preds = infer_model(img_in)[0]

        for ba in range(preds.shape[0]):
            pred = np.squeeze(preds[ba][:, 2:, :])
            results = ""
            confidence = 0.0
            pred = pred.T
            table_pred = pred
            res = table_pred.argmax(axis=1)
            preb_labels = []
            for i, one in enumerate(res):
                if one < len(chars) and (i == 0 or (one != res[i-1])):
                    preb_labels.append(one)
                    results += chars[one]
                    confidence += table_pred[i][one]
            confidence /= len(results)
            for i, label in enumerate([preb_labels]):
                if len(label) != len(targets[ba]):
                    Tn_1 += 1
                    continue
                if (np.asarray(targets[ba]) == np.asarray(label)).all():
                    Tp += 1
                else:
                    Tn_2 += 1

    Acc = Tp * 1.0 / (Tp + Tn_1 + Tn_2)
    print("[Info] Test Accuracy: {}".format(Acc))
    t2 = time.time()
    print("[Info] Test Speed: {}s 1/{}]".format((t2 - t1) / len(datasets), len(datasets)))


if __name__ == '__main__':
    args = parser_args()

    infer_model = None
    use_lynxi = False
    if len(args.mean) < 3:
        args.mean = args.mean * 3

    if 'Net_0' in args.model:
        infer_model = lynxiInfer(args.model)
        name = str(Path(args.model).parents[0])
        use_lynxi = True
        args.batch_size = infer_model.batch_size
    else:
        args.weight, args.model = args.model, args.model.replace("caffemodel", "prototxt")
        infer_model = CaffeInfer(args.model, args.weight)
        name = str(Path(args.model).stem)
        use_lynxi = False

    args.use_lynxi = use_lynxi

    val(args, infer_model)