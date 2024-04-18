from pathlib import Path
import argparse

import sys, os
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, pad_to_batch

CODE_ROOT = FILE.parent / 'SeAFusion'
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))  # add CODE_ROOT to PATH
from FusionNet import FusionNet
from model_TII import BiSeNet
from utils import SegmentationMetric, RGB2YCrCb, YCbCr2RGB, save_img_single

from tqdm import tqdm

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from torch.utils.data.dataset import Dataset
from PIL import Image
from natsort import natsorted

class Fusion_val_dataset(Dataset):
    def __init__(self, mode, dataset_root):
        super(Fusion_val_dataset, self).__init__()
        assert mode in ['test'], 'split must be "test"'

        self.mode = mode
        self.ignore_lb = 255

        self.vis_dir = os.path.join(dataset_root, mode, 'vi')
        self.ir_dir = os.path.join(dataset_root, mode, 'ir')
        self.label_dir = os.path.join(dataset_root, mode, 'label')

        self.filenames = natsorted(os.listdir(self.vis_dir))

        self.length = len(self.filenames)

    def __getitem__(self, index):
        img_name = self.filenames[index]
        vis_path = os.path.join(self.vis_dir, img_name)
        ir_path = os.path.join(self.ir_dir, img_name)          
        img_vis = self.imread(path=vis_path)
        img_ir = self.imread(path=ir_path, vis_flage=False)

        label_path = os.path.join(self.label_dir, img_name)  
        label = Image.open(label_path)
        label = np.array(label).astype(np.int64)[np.newaxis, :]

        return img_vis, img_ir, label, img_name

    def __len__(self):
        return self.length
    
    @staticmethod
    def imread(path, label=False, vis_flage=True):
        if label:
            img = Image.open(path)
            im_ts = TF.to_tensor(img) * 255
        else:
            if vis_flage: ## visible images; RGB channel
                img = Image.open(path).convert('RGB')
                im_ts = TF.to_tensor(img)
            else: ## infrared images single channel 
                img = Image.open(path).convert('L') 
                im_ts = TF.to_tensor(img)
        return im_ts    

class segment_evaluate:
    def __init__(self,
                 model_path,
                 scales=[1],
                 n_classes=9,
                 lb_ignore=[255],
                 cropsize=480,
                 flip=True) -> None:
        model = BiSeNet(n_classes=n_classes)
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        self.net = model

        self.n_classes = n_classes
        self.scales = scales
        self.lb_ignore = lb_ignore
        self.cropsize = cropsize
        self.flip = flip

        self.device = torch.device('cpu')
        self.seg_metric = SegmentationMetric(n_classes, device=self.device)
        self.hist = np.zeros((n_classes, n_classes), dtype=np.float32)

    def pad_tensor(self, inten, size):
        N, C, H, W = inten.size()
        outten = torch.zeros(N, C, size[0], size[1])
        outten.requires_grad = False
        margin_h, margin_w = size[0] - H, size[1] - W
        hst, hed = margin_h // 2, margin_h // 2 + H
        wst, wed = margin_w // 2, margin_w // 2 + W
        outten[:, :, hst:hed, wst:wed] = inten
        return outten, [hst, hed, wst, wed]

    def eval_chip(self, crop):
        with torch.no_grad():
            out = self.net(crop)[0]
            prob = F.softmax(out, 1)
            if self.flip:
                crop = torch.flip(crop, dims=(3,))
                out = self.net(crop)[0]
                out = torch.flip(out, dims=(3,))
                prob += F.softmax(out, 1)
            prob = torch.exp(prob)
        return prob

    def crop_eval(self, im):
        cropsize = self.cropsize
        stride_rate = 5 / 6.0
        N, C, H, W = im.size()
        long_size, short_size = (H, W) if H > W else (W, H)
        if long_size < cropsize:
            im, indices = self.pad_tensor(im, (cropsize, cropsize))
            prob = self.eval_chip(im)
            prob = prob[:, :, indices[0] : indices[1], indices[2] : indices[3]]
        else:
            stride = math.ceil(cropsize * stride_rate)
            if short_size < cropsize:
                if H < W:
                    im, indices = self.pad_tensor(im, (cropsize, W))
                else:
                    im, indices = self.pad_tensor(im, (H, cropsize))
            N, C, H, W = im.size()
            n_x = math.ceil((W - cropsize) / stride) + 1
            n_y = math.ceil((H - cropsize) / stride) + 1
            prob = torch.zeros(N, self.n_classes, H, W)
            prob.requires_grad = False
            for iy in range(n_y):
                for ix in range(n_x):
                    hed, wed = (
                        min(H, stride * iy + cropsize),
                        min(W, stride * ix + cropsize),
                    )
                    hst, wst = hed - cropsize, wed - cropsize
                    chip = im[:, :, hst:hed, wst:wed]
                    prob_chip = self.eval_chip(chip)
                    prob[:, :, hst:hed, wst:wed] += prob_chip
            if short_size < cropsize:
                prob = prob[:, :, indices[0] : indices[1], indices[2] : indices[3]]
        return prob

    def scale_crop_eval(self, im, scale):
        N, C, H, W = im.size()
        new_hw = [int(H * scale), int(W * scale)]
        im = F.interpolate(im, new_hw, mode='bilinear', align_corners=True)
        prob = self.crop_eval(im)
        prob = F.interpolate(prob, (H, W), mode='bilinear', align_corners=True)
        return prob

    def compute_hist(self, pred, lb):
        n_classes = self.n_classes
        ignore_idx = self.lb_ignore
        keep = np.logical_not(lb == ignore_idx)
        merge = pred[keep] * n_classes + lb[keep]
        hist = np.bincount(merge, minlength=n_classes ** 2)
        hist = hist.reshape((n_classes, n_classes))
        return hist

    def evaluate(self, imgs, label):
        N, _, H, W = label.shape

        probs = torch.zeros((N, self.n_classes, H, W))
        probs.requires_grad = False
        probs_torch = torch.zeros((N, self.n_classes, H, W))
        probs_torch.requires_grad = False
        for sc in self.scales:
            prob = self.scale_crop_eval(imgs, sc)
            probs_torch += prob
            probs += prob
        seg_results = torch.argmax(probs_torch, dim=1, keepdim=True)
        self.seg_metric.addBatch(seg_results, label, self.lb_ignore)
        probs = probs.data.numpy()
        preds = np.argmax(probs, axis=1)
        hist_once = self.compute_hist(preds, label.data.numpy().squeeze(1))
        self.hist = self.hist + hist_once

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--dataset_root', type=str, default='./datasets/MSRS/', help='dataset root path')
    parser.add_argument('--save_dir', type=str, default='./fusion_result/', help='result save path')
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parser_args()

    save_dir = args.save_dir

    infer_model = None
    batch_size = 1
    if '.pt' in args.model or '.pth' in args.model or 'torchscript' in args.model:
        infer_model = FusionNet(output=1)
        infer_model.load_state_dict(torch.load(args.model, map_location=torch.device('cpu')))
        infer_model.eval()
        save_dir += 'torch'
        name = str(Path(args.model).stem)
        use_apu = False
    elif 'Net_0' in args.model:
        infer_model = lynxiInfer(args.model, args.device)
        name = str(Path(args.model).parents[0])
        save_dir += 'apu'
        use_apu = True
        batch_size = infer_model.batch_size

    segment_eva = segment_evaluate('./SeAFusion/model/Fusion/model_final.pth')

    test_dataset = Fusion_val_dataset('test', dataset_root=args.dataset_root)
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
        drop_last=False,
    )

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for img_vis, img_ir, label, im_name in tqdm(test_loader):
            vi_Y, vi_Cb, vi_Cr = RGB2YCrCb(img_vis)
            if use_apu:
                vi_Y_np = vi_Y.half().numpy()
                vi_Y_np_tmp, valid_batch = pad_to_batch(vi_Y_np, batch_size)
                img_ir_np_tmp, valid_batch = pad_to_batch(img_ir.half().numpy(), batch_size)
                apu_in = np.concatenate([vi_Y_np_tmp, img_ir_np_tmp], axis=1)
                fused_img = infer_model(apu_in)[0][:valid_batch]
                fused_img = torch.from_numpy(fused_img)
            else:
                fused_img = infer_model(vi_Y, img_ir)
            fused_img = YCbCr2RGB(fused_img, vi_Cb, vi_Cr)
            for k in range(len(im_name)):
                img_name = im_name[k]
                save_path = os.path.join(save_dir, img_name)
                save_img_single(fused_img[k, ::], save_path)
            segment_eva.evaluate(fused_img, label)
    
    IOUs = np.diag(segment_eva.hist) / (
        np.sum(segment_eva.hist, axis=0) + np.sum(segment_eva.hist, axis=1) - np.diag(segment_eva.hist)
    )
    mIOU = np.mean(IOUs)
    mIOU = mIOU
    mIoU_torch = np.array(segment_eva.seg_metric.meanIntersectionOverUnion().item())
    IoU_list = IOUs.tolist()
    IoU_list.append(mIOU)
    IoU_list = [round(100 * i, 2) for i in IoU_list]
    print('{} | IoU:{}, mIoU:{:.4f}'.format(name, IoU_list, mIoU_torch))