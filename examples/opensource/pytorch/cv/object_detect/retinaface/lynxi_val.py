from __future__ import print_function
import os
import argparse
import cv2
import sys
import torch
import torch.backends.cudnn as cudnn
import numpy as np

from pathlib import Path
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'Pytorch_Retinaface'  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from data import cfg_re50, cfg_mnet
from layers.functions.prior_box import PriorBox
from utils.nms.py_cpu_nms import py_cpu_nms
from models.retinaface import RetinaFace
from utils.box_utils import decode, decode_landm
from utils.timer import Timer

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, torchInfer

def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    print('Missing keys:{}'.format(len(missing_keys)))
    print('Unused checkpoint keys:{}'.format(len(unused_pretrained_keys)))
    print('Used keys:{}'.format(len(used_pretrained_keys)))
    assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'
    return True


def remove_prefix(state_dict, prefix):
    ''' Old style model is stored with all names of parameters sharing common prefix 'module.' '''
    print('remove prefix \'{}\''.format(prefix))
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}

def load_model(model, pretrained_path, load_to_cpu):
    print('Loading pretrained model from {}'.format(pretrained_path))
    if load_to_cpu:
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage)
    else:
        device = torch.cuda.current_device()
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage.cuda(device))
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model


def parse_opt():
    parser = argparse.ArgumentParser(description='Retinaface')
    parser.add_argument('-m', '--model_path', default='./weights/retinaface_resnet50.pth',
                        type=str, help='Trained state_dict file path to open')
    parser.add_argument('--network', default='resnet50', help='Backbone network mobile0.25 or resnet50')
    parser.add_argument('--save_folder', default='./infer_result', type=str, help='Dir to save txt results')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[800, 1200], help='image (h, w)')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--dataset_folder', default='./datasets/WIDER_val/', type=str, help='dataset path')
    parser.add_argument('--confidence_threshold', default=0.02, type=float, help='confidence_threshold')
    parser.add_argument('--top_k', default=5000, type=int, help='top_k')
    parser.add_argument('--nms_threshold', default=0.4, type=float, help='nms_threshold')
    parser.add_argument('--keep_top_k', default=750, type=int, help='keep_top_k')
    args = parser.parse_args()
    return args

def main(args):
    torch.set_grad_enabled(False)

    cfg = None
    if args.network == "mobile0.25":
        cfg = cfg_mnet
    elif args.network == "resnet50":
        cfg = cfg_re50

    use_lynxi = False
    use_torch = False
    model = None
    if 'Net_0' in args.model_path:
        use_lynxi = True
        model = lynxiInfer(args.model_path, cover_type=False)
    elif '.pt' in args.model_path:
        print('use torch')
        use_lynxi = False
        use_torch = True
        model = RetinaFace(cfg=cfg_re50, phase = 'test')
        model = load_model(model, args.model_path, True)
        model.eval()

    # testing dataset
    testset_folder = os.path.join(args.dataset_folder, "images")
    testset_list = os.path.join(args.dataset_folder, "wider_val.txt")

    with open(testset_list, 'r') as fr:
        test_dataset = fr.read().split()
    num_images = len(test_dataset)

    _t = {'forward_pass': Timer(), 'misc': Timer()}

    # testing begin
    for i, img_name in tqdm(enumerate(test_dataset), total=num_images):
        if img_name[-3:]=="jpg":
            image_path = os.path.join(testset_folder, img_name)
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            
            im_shape = img.shape
            target_w = args.imgsz[1]
            target_h = args.imgsz[0]
            r_w = target_w/im_shape[1]
            r_h = target_h/im_shape[0]
            resize = torch.tensor([r_w, r_h, r_w, r_h])
            resize1 = torch.tensor([r_w, r_h, r_w, r_h, r_w, r_h, r_w, r_h, r_w, r_h])
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            im_height, im_width, _ = img.shape
            scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
            _t['forward_pass'].tic()

            if use_lynxi:
                img = np.expand_dims(img, axis=0)
                loc_np, conf_np, landms_np = model(img)
                img = img.transpose(0, 3, 1, 2)
                loc = torch.from_numpy(loc_np.astype("float32"))
                conf = torch.from_numpy(conf_np.astype("float32"))
                landms = torch.from_numpy(landms_np.astype("float32"))
            elif use_torch:
                img = np.float32(img)
                img -= args.mean
                img = img.transpose(2, 0, 1)
                img = torch.from_numpy(img).unsqueeze(0)
                loc, conf, landms = model(img)
            else:
                raise ValueError('Invalid frame type!')

            _t['forward_pass'].toc()
            _t['misc'].tic()
            priorbox = PriorBox(cfg, image_size=(im_height, im_width))
            priors = priorbox.forward()
            priors = priors
            prior_data = priors.data
            boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
            boxes = boxes * scale / resize
            boxes = boxes.cpu().numpy()
            scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
            landms = decode_landm(landms.data.squeeze(0), prior_data, cfg['variance'])
            scale1 = torch.Tensor([img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                                   img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                                   img.shape[3], img.shape[2]])
            landms = landms * scale1 / resize1
            landms = landms.cpu().numpy()

            # ignore low scores
            inds = np.where(scores > args.confidence_threshold)[0]
            boxes = boxes[inds]
            landms = landms[inds]
            scores = scores[inds]

            # keep top-K before NMS
            order = scores.argsort()[::-1]
            boxes = boxes[order]
            landms = landms[order]
            scores = scores[order]

            # do NMS
            dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
            keep = py_cpu_nms(dets, args.nms_threshold)
            dets = dets[keep, :]
            landms = landms[keep]

            dets = np.concatenate((dets, landms), axis=1)
            _t['misc'].toc()

            # --------------------------------------------------------------------
            save_name = os.path.join(args.save_folder, img_name[:-4] + ".txt")
            dirname = os.path.dirname(save_name)
            if not os.path.isdir(dirname):
                os.makedirs(dirname)
            with open(save_name, "w") as fd:
                bboxs = dets
                file_name = os.path.basename(save_name)[:-4] + "\n"
                bboxs_num = str(len(bboxs)) + "\n"
                fd.write(file_name)
                fd.write(bboxs_num)
                for box in bboxs:
                    x = int(box[0])
                    y = int(box[1])
                    w = int(box[2]) - int(box[0])
                    h = int(box[3]) - int(box[1])
                    confidence = str(box[4])
                    line = str(x) + " " + str(y) + " " + str(w) + " " + str(h) + " " + confidence + " \n"
                    fd.write(line)
            # print('im_detect: {:d}/{:d} forward_pass_time: {:.4f}s misc: {:.4f}s'.format(i + 1, num_images, _t['forward_pass'].average_time, _t['misc'].average_time))


if __name__ == "__main__":
    args = parse_opt()
    print(args)
    main(args)