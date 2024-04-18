import sys, os

import cv2
import numpy as np
# 这行代码设置了numpy数组的打印格式，其中precision=4表示小数点后保留4位，
# suppress=True表示抑制小数点的科学计数法表示，linewidth=200表示每行的字符宽度为200。
np.set_printoptions(precision=4, suppress=True, linewidth=200)
from tqdm import tqdm

import argparse

from pathlib import Path
FILE = Path(__file__).resolve()

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, onnxInfer, pad_to_batch

"""Validation script."""
import json
import torch

from alphapose.models import builder
from alphapose.utils.config import update_config
from alphapose.utils.metrics import evaluate_mAP
from alphapose.utils.transforms import (flip, flip_heatmap,
                                        get_func_heatmap_to_coord)


parser = argparse.ArgumentParser(description='AlphaPose Validate')
parser.add_argument('--cfg',
                    help='experiment configure file name',
                    required=True,
                    type=str)
parser.add_argument('--dataset',
                    help='dataset root path',
                    required=True,
                    type=str)
parser.add_argument('--checkpoint',
                    help='checkpoint file name',
                    required=True,
                    type=str)
parser.add_argument('--batch',
                    help='validation batch size',
                    default=32,
                    type=int)
parser.add_argument('--num_workers',
                    help='validation dataloader number of workers',
                    default=20,
                    type=int)
parser.add_argument('--flip-test',
                    default=False,
                    dest='flip_test',
                    help='flip test',
                    action='store_true')
parser.add_argument('--detector', dest='detector',
                    help='detector name', default="yolo")
parser.add_argument('--oks-nms',
                    default=False,
                    dest='oks_nms',
                    help='use oks nms',
                    action='store_true')
parser.add_argument('--ppose-nms',
                    default=False,
                    dest='ppose_nms',
                    help='use pPose nms, recommended',
                    action='store_true')

opt = parser.parse_args()
cfg = update_config(opt.cfg)

# use dataset root update config
cfg.DATASET.VAL.ROOT = opt.dataset

print(opt)

opt.device = torch.device("cpu")

run_mode = ['use_torch', 'use_onnx', 'use_lynxi']

def validate_gt(m, cfg, heatmap_to_coord, batch_size=20, num_workers=20, use_mode='use_torch'):
    gt_val_dataset = builder.build_dataset(cfg.DATASET.VAL, preset_cfg=cfg.DATA_PRESET, train=False)
    eval_joints = gt_val_dataset.EVAL_JOINTS

    gt_val_loader = torch.utils.data.DataLoader(
        gt_val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    kpt_json = []
    if use_mode == run_mode[0]:
        m.eval()

    norm_type = cfg.LOSS.get('NORM_TYPE', None)
    hm_size = cfg.DATA_PRESET.HEATMAP_SIZE
    combined_loss = (cfg.LOSS.get('TYPE') == 'Combined')

    mean_ = torch.Tensor([0.406, 0.457, 0.480])
    mean_ = mean_.reshape(1, 3, 1, 1)

    halpe = (cfg.DATA_PRESET.NUM_JOINTS == 133) or (cfg.DATA_PRESET.NUM_JOINTS == 136) or (cfg.DATA_PRESET.NUM_JOINTS == 26)
    noop_kps = [0.] * (136 - 26) * 3

    for inps, labels, label_masks, img_ids, bboxes in tqdm(gt_val_loader, dynamic_ncols=True):
        if use_mode == run_mode[2]:
            in_ = (inps + mean_)* 255
            in_ = in_.permute(0, 2, 3, 1).numpy().astype(np.uint8)
            tmp_in, valid_batch = pad_to_batch(in_, batch_size)
            output = m(tmp_in)[0]
            output = torch.from_numpy(output[:valid_batch])
        elif use_mode == run_mode[1]:
            output = m(inps.numpy())[0]
            output = torch.from_numpy(output)
        else:
            output = m(inps)

        if opt.flip_test:
            if isinstance(inps, list):
                inps_flip = [flip(inp) for inp in inps]
            else:
                inps_flip = flip(inps)
            output_flip = flip_heatmap(m(inps_flip), gt_val_dataset.joint_pairs, shift=True)
            pred_flip = output_flip[:, eval_joints, :, :]
        else:
            output_flip = None
            pred_flip = None

        pred = output
        assert pred.dim() == 4
        pred = pred[:, eval_joints, :, :]

        if output.size()[1] == 68:
            face_hand_num = 42
        else:
            face_hand_num = 110

        for i in range(output.shape[0]):
            bbox = bboxes[i].tolist()
            if combined_loss:
                pose_coords_body_foot, pose_scores_body_foot = heatmap_to_coord[0](
                    pred[i][gt_val_dataset.EVAL_JOINTS[:-face_hand_num]], bbox, hm_shape=hm_size, norm_type=norm_type, 
                    hms_flip=pred_flip[i][gt_val_dataset.EVAL_JOINTS[:-face_hand_num]] if pred_flip is not None else None)
                pose_coords_face_hand, pose_scores_face_hand = heatmap_to_coord[1](
                    pred[i][gt_val_dataset.EVAL_JOINTS[-face_hand_num:]], bbox, hm_shape=hm_size, norm_type=norm_type, 
                    hms_flip=pred_flip[i][gt_val_dataset.EVAL_JOINTS[-face_hand_num:]] if pred_flip is not None else None)
                pose_coords = np.concatenate((pose_coords_body_foot, pose_coords_face_hand), axis=0)
                pose_scores = np.concatenate((pose_scores_body_foot, pose_scores_face_hand), axis=0)
            else:
                pose_coords, pose_scores = heatmap_to_coord(
                    pred[i][gt_val_dataset.EVAL_JOINTS], bbox, hm_shape=hm_size, norm_type=norm_type, 
                    hms_flip=pred_flip[i][gt_val_dataset.EVAL_JOINTS] if pred_flip is not None else None)

            keypoints = np.concatenate((pose_coords, pose_scores), axis=1)
            keypoints = keypoints.reshape(-1).tolist()
            if cfg.DATA_PRESET.NUM_JOINTS == 26:
                keypoints += noop_kps

            # import pdb; pdb.set_trace()
            data = dict()
            data['bbox'] = bboxes[i].tolist()
            data['image_id'] = int(img_ids[i])
            data['score'] = float(np.mean(pose_scores) + 1.25 * np.max(pose_scores))
            data['category_id'] = 1
            data['keypoints'] = keypoints

            kpt_json.append(data)
    Path('exp/json/').mkdir(parents=True, exist_ok=True)

    sysout = sys.stdout
    with open('./exp/json/validate_gt_kpt.json', 'w') as fid:
        json.dump(kpt_json, fid)
    res = evaluate_mAP('./exp/json/validate_gt_kpt.json', ann_type='keypoints', ann_file=os.path.join(cfg.DATASET.VAL.ROOT, cfg.DATASET.VAL.ANN), halpe=halpe)
    sys.stdout = sysout
    return res


if __name__ == "__main__":
    if 'Net_0' in opt.checkpoint:
        m = lynxiInfer(model_path=opt.checkpoint)
        use_mode = run_mode[2]
        opt.batch = m.batch_size
    elif '.onnx' in opt.checkpoint:
        m = onnxInfer(model_path=opt.checkpoint)
        use_mode = run_mode[1]
    else:
        m = builder.build_sppe(cfg.MODEL, preset_cfg=cfg.DATA_PRESET)

        print(f'Loading model from {opt.checkpoint}...')
        m.load_state_dict(torch.load(opt.checkpoint, map_location=opt.device))
        use_mode = run_mode[0]

    heatmap_to_coord = get_func_heatmap_to_coord(cfg)

    with torch.no_grad():
        gt_AP = validate_gt(m, cfg, heatmap_to_coord, opt.batch, opt.num_workers, use_mode)

    if cfg.DATA_PRESET.NUM_JOINTS == 26:
        gt_AP.pop('face')
        gt_AP.pop('hand')
        gt_AP.pop('fullbody')

    print('##### gt box: {} mAP  #####'.format(gt_AP))
