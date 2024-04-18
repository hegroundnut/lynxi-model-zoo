import os
import argparse
import numpy as np

import time
import sys
from pathlib import Path
import torch
import cv2
import json
import copy
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import math
from scipy.ndimage.filters import gaussian_filter

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'pytorch-openpose'  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from src import util
from src.model import bodypose_model
from src.model import handpose_model

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, torchInfer

def body_infer(oriImg, model, imgsz, use_lynxi, use_torch):
    # scale_search = [0.5, 1.0, 1.5, 2.0]
    scale_search = [0.5]
    boxsize = 368
    stride = 8
    padValue = 128
    thre1 = 0.1
    thre2 = 0.05
    multiplier = [x * boxsize / oriImg.shape[0] for x in scale_search]
    heatmap_avg = np.zeros((oriImg.shape[0], oriImg.shape[1], 19))
    paf_avg = np.zeros((oriImg.shape[0], oriImg.shape[1], 38))

    for m in range(len(multiplier)):
        # scale = multiplier[m]
        # imageToTest = cv2.resize(oriImg, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        imageToTest_padded, im, pad = preprocess(oriImg, imgsz, use_lynxi, padValue)
        if not use_lynxi and not use_torch:
            data = torch.from_numpy(im).float()
            with torch.no_grad():
                Mconv7_stage6_L1, Mconv7_stage6_L2 = model(data)
            Mconv7_stage6_L1 = Mconv7_stage6_L1.cpu().numpy()
            Mconv7_stage6_L2 = Mconv7_stage6_L2.cpu().numpy()
        else:
            Mconv7_stage6_L1, Mconv7_stage6_L2 = model(im)

        # extract outputs, resize, and remove padding
        # heatmap = np.transpose(np.squeeze(net.blobs[output_blobs.keys()[1]].data), (1, 2, 0))  # output 1 is heatmaps
        heatmap = np.transpose(np.squeeze(Mconv7_stage6_L2), (1, 2, 0))  # output 1 is heatmaps
        heatmap = cv2.resize(heatmap, (0, 0), fx=stride, fy=stride, interpolation=cv2.INTER_CUBIC)
        heatmap = heatmap[:imageToTest_padded.shape[0] - pad[2], :imageToTest_padded.shape[1] - pad[3], :]
        heatmap = cv2.resize(heatmap, (oriImg.shape[1], oriImg.shape[0]), interpolation=cv2.INTER_CUBIC)

        # paf = np.transpose(np.squeeze(net.blobs[output_blobs.keys()[0]].data), (1, 2, 0))  # output 0 is PAFs
        paf = np.transpose(np.squeeze(Mconv7_stage6_L1), (1, 2, 0))  # output 0 is PAFs
        paf = cv2.resize(paf, (0, 0), fx=stride, fy=stride, interpolation=cv2.INTER_CUBIC)
        paf = paf[:imageToTest_padded.shape[0] - pad[2], :imageToTest_padded.shape[1] - pad[3], :]
        paf = cv2.resize(paf, (oriImg.shape[1], oriImg.shape[0]), interpolation=cv2.INTER_CUBIC)

        heatmap_avg += heatmap_avg + heatmap / len(multiplier)
        paf_avg += + paf / len(multiplier)

    all_peaks = []
    peak_counter = 0

    for part in range(18):
        map_ori = heatmap_avg[:, :, part]
        one_heatmap = gaussian_filter(map_ori, sigma=3)

        map_left = np.zeros(one_heatmap.shape)
        map_left[1:, :] = one_heatmap[:-1, :]
        map_right = np.zeros(one_heatmap.shape)
        map_right[:-1, :] = one_heatmap[1:, :]
        map_up = np.zeros(one_heatmap.shape)
        map_up[:, 1:] = one_heatmap[:, :-1]
        map_down = np.zeros(one_heatmap.shape)
        map_down[:, :-1] = one_heatmap[:, 1:]

        peaks_binary = np.logical_and.reduce(
            (one_heatmap >= map_left, one_heatmap >= map_right, one_heatmap >= map_up, one_heatmap >= map_down, one_heatmap > thre1))
        peaks = list(zip(np.nonzero(peaks_binary)[1], np.nonzero(peaks_binary)[0]))  # note reverse
        peaks_with_score = [x + (map_ori[x[1], x[0]],) for x in peaks]
        peak_id = range(peak_counter, peak_counter + len(peaks))
        peaks_with_score_and_id = [peaks_with_score[i] + (peak_id[i],) for i in range(len(peak_id))]

        all_peaks.append(peaks_with_score_and_id)
        peak_counter += len(peaks)

    # find connection in the specified sequence, center 29 is in the position 15
    limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], \
                [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], \
                [1, 16], [16, 18], [3, 17], [6, 18]]
    # the middle joints heatmap correpondence
    mapIdx = [[31, 32], [39, 40], [33, 34], [35, 36], [41, 42], [43, 44], [19, 20], [21, 22], \
                [23, 24], [25, 26], [27, 28], [29, 30], [47, 48], [49, 50], [53, 54], [51, 52], \
                [55, 56], [37, 38], [45, 46]]

    connection_all = []
    special_k = []
    mid_num = 10

    for k in range(len(mapIdx)):
        score_mid = paf_avg[:, :, [x - 19 for x in mapIdx[k]]]
        candA = all_peaks[limbSeq[k][0] - 1]
        candB = all_peaks[limbSeq[k][1] - 1]
        nA = len(candA)
        nB = len(candB)
        indexA, indexB = limbSeq[k]
        if (nA != 0 and nB != 0):
            connection_candidate = []
            for i in range(nA):
                for j in range(nB):
                    vec = np.subtract(candB[j][:2], candA[i][:2])
                    norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1])
                    norm = max(0.001, norm)
                    vec = np.divide(vec, norm)

                    startend = list(zip(np.linspace(candA[i][0], candB[j][0], num=mid_num), \
                                        np.linspace(candA[i][1], candB[j][1], num=mid_num)))

                    vec_x = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 0] \
                                        for I in range(len(startend))])
                    vec_y = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 1] \
                                        for I in range(len(startend))])

                    score_midpts = np.multiply(vec_x, vec[0]) + np.multiply(vec_y, vec[1])
                    score_with_dist_prior = sum(score_midpts) / len(score_midpts) + min(
                        0.5 * oriImg.shape[0] / norm - 1, 0)
                    criterion1 = len(np.nonzero(score_midpts > thre2)[0]) > 0.8 * len(score_midpts)
                    criterion2 = score_with_dist_prior > 0
                    if criterion1 and criterion2:
                        connection_candidate.append(
                            [i, j, score_with_dist_prior, score_with_dist_prior + candA[i][2] + candB[j][2]])

            connection_candidate = sorted(connection_candidate, key=lambda x: x[2], reverse=True)
            connection = np.zeros((0, 5))
            for c in range(len(connection_candidate)):
                i, j, s = connection_candidate[c][0:3]
                if (i not in connection[:, 3] and j not in connection[:, 4]):
                    connection = np.vstack([connection, [candA[i][3], candB[j][3], s, i, j]])
                    if (len(connection) >= min(nA, nB)):
                        break

            connection_all.append(connection)
        else:
            special_k.append(k)
            connection_all.append([])

    # last number in each row is the total parts number of that person
    # the second last number in each row is the score of the overall configuration
    subset = -1 * np.ones((0, 20))
    candidate = np.array([item for sublist in all_peaks for item in sublist])

    for k in range(len(mapIdx)):
        if k not in special_k:
            partAs = connection_all[k][:, 0]
            partBs = connection_all[k][:, 1]
            indexA, indexB = np.array(limbSeq[k]) - 1

            for i in range(len(connection_all[k])):  # = 1:size(temp,1)
                found = 0
                subset_idx = [-1, -1]
                for j in range(len(subset)):  # 1:size(subset,1):
                    if subset[j][indexA] == partAs[i] or subset[j][indexB] == partBs[i]:
                        subset_idx[found] = j
                        found += 1

                if found == 1:
                    j = subset_idx[0]
                    if subset[j][indexB] != partBs[i]:
                        subset[j][indexB] = partBs[i]
                        subset[j][-1] += 1
                        subset[j][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]
                elif found == 2:  # if found 2 and disjoint, merge them
                    j1, j2 = subset_idx
                    membership = ((subset[j1] >= 0).astype(int) + (subset[j2] >= 0).astype(int))[:-2]
                    if len(np.nonzero(membership == 2)[0]) == 0:  # merge
                        subset[j1][:-2] += (subset[j2][:-2] + 1)
                        subset[j1][-2:] += subset[j2][-2:]
                        subset[j1][-2] += connection_all[k][i][2]
                        subset = np.delete(subset, j2, 0)
                    else:  # as like found == 1
                        subset[j1][indexB] = partBs[i]
                        subset[j1][-1] += 1
                        subset[j1][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]

                # if find no partA in the subset, create a new subset
                elif not found and k < 17:
                    row = -1 * np.ones(20)
                    row[indexA] = partAs[i]
                    row[indexB] = partBs[i]
                    row[-1] = 2
                    row[-2] = sum(candidate[connection_all[k][i, :2].astype(int), 2]) + connection_all[k][i][2]
                    subset = np.vstack([subset, row])
    # delete some rows of subset which has few parts occur
    deleteIdx = []
    for i in range(len(subset)):
        if subset[i][-1] < 4 or subset[i][-2] / subset[i][-1] < 0.4:
            deleteIdx.append(i)
    subset = np.delete(subset, deleteIdx, axis=0)

    # subset: n*20 array, 0-17 is the index in candidate, 18 is the total score, 19 is the total parts
    # candidate: x, y, score, id
    return candidate, subset

def preprocess(oriImg, imgsz, use_lynxi, padValue):
    h, w, _ = oriImg.shape
    h_scale = imgsz[0] / h
    w_scale = imgsz[1] / w
    scale = min(h_scale, w_scale)
    resize_img = cv2.resize(oriImg, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    top, left = 0, 0
    bottom = imgsz[0] - resize_img.shape[0]
    right = imgsz[1] - resize_img.shape[1]
    pad_img = cv2.copyMakeBorder(resize_img,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(padValue,padValue,padValue))

    if not use_lynxi:
        img = np.transpose(np.float32(pad_img[:, :, :, np.newaxis]), (3, 2, 0, 1)) / 256 - 0.5 #(1, 3, 184, 368)
    else:
        img = np.transpose(pad_img[:, :, :, np.newaxis], (3, 0, 1, 2)) #(1, 184, 368, 3)
    img = np.ascontiguousarray(img)
    pad = [0, 0, bottom, right]

    return pad_img, img, pad

def convert_to_coco(json_file, cocoGt):
    keypoints_openpose_map = ["nose", "Neck", "right_shoulder", "right_elbow", "right_wrist", "left_shoulder", "left_elbow", "left_wrist",  \
                        "right_hip", "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle", "right_eye", "left_eye", "right_ear", "left_ear"]
    temp_json = []
    images_list = cocoGt.dataset["images"]
    with open(json_file, 'r') as f:
        res_json = json.load(f)
    for res in res_json:
        image_name = res["image_name"]
        keypoints = res["keypoints"]
        if len(keypoints) == 0:
            continue
        for image in images_list:
            if image_name == image["file_name"]:
                image_id = image["id"]
                break
        person_num = int(len(keypoints) / (len(keypoints_openpose_map) * 3))
        # print(len(keypoints), len(keypoints_openpose_map), person_num)
        for i in range(person_num):
            data = dict()
            data['image_id'] = int(image_id)
            data['category_id'] = 1
            data['keypoints'] = []
            score_list = []
            for point_name in cocoGt.dataset["categories"][0]["keypoints"]:
                point_id = keypoints_openpose_map.index(point_name)
                x = keypoints[(i * len(keypoints_openpose_map) + point_id) * 3]
                y = keypoints[(i * len(keypoints_openpose_map) + point_id) * 3 + 1]
                score = keypoints[(i * len(keypoints_openpose_map) + point_id) * 3 + 2]
                data['keypoints'].append(x)
                data['keypoints'].append(y)
                data['keypoints'].append(score)
                score_list.append(score)
            data['score'] = float(sum(score_list)/len(score_list) + 1.25 * max(score_list))
            temp_json.append(data)
    with open('temp.json', 'w') as fid:
        json.dump(temp_json, fid)

def main(args):
    # creat save path
    output_dir = "./results"
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    output_img_dir = os.path.join(output_dir, 'images')
    if not os.path.exists(output_img_dir):
        os.mkdir(output_img_dir)

    # initialize net
    if 'Net_0' in args.model:
        use_lynxi = True
        use_torch = False
        model = lynxiInfer(args.model, cover_type=False)
    else:
        use_lynxi = False
        if 'torchscript' in args.model:
            use_torch = True
            model = torchInfer(args.model)
        else:
            use_torch = False
            if "body" in args.model:
                model = bodypose_model()
                model_dict = util.transfer(model, torch.load(args.model))
            elif "hand" in args.model:
                model  = handpose_model()
                model_dict = util.transfer(model, torch.load(args.model))

            model.load_state_dict(model_dict)
            model.eval()
    batch_size = 1
    
    decode_time = 0.0
    # test images
    if os.path.isdir(args.input):
        img_list = []
        filename_list = []
        results_list = []
        cn = 0
        for root, dirs, filenames in os.walk(args.input):
            for filename in tqdm(filenames):
                if os.path.splitext(filename)[-1].lower() not in ['.jpg','.png','.jpeg','.bmp','.webp']:
                    continue
                cn += 1
                img_file = os.path.join(root, filename)

                # img
                start_time = time.time()
                oriImg = cv2.imread(img_file)  # B,G,R order
                if oriImg is None:
                    print("{} imdecode is None.".format(img_file))
                    continue
                if len(oriImg.shape) != 3:
                    oriImg = cv2.cvtColor(oriImg, cv2.COLOR_GRAY2BGR)
                decode_time += time.time() - start_time
                
                img_list.append(oriImg)
                filename_list.append(filename)
                if len(img_list) == batch_size:
                    for i, filename in enumerate(filename_list):
                        # predict
                        candidate, subset = body_infer(img_list[i], model, args.imgsz, use_lynxi, use_torch)
                        # print("predict person nums: {}".format(subset.shape[0]))
                        # save result
                        res_dict = dict()
                        res_dict['image_name'] = filename
                        res_dict['keypoints'] = []
                        for n in range(len(subset)):
                            for i in range(18):
                                index = int(subset[n][i])
                                if index == -1:
                                    x, y, score = 0, 0, 0.0
                                else:
                                    x, y, score = candidate[index][0:3]
                                res_dict['keypoints'].append(x)
                                res_dict['keypoints'].append(y)
                                res_dict['keypoints'].append(score)
                        results_list.append(res_dict)
                        
                    img_list.clear()
                    filename_list.clear()
                    
        if len(img_list):
            for i, filename in enumerate(filename_list):
                candidate, subset = model(img_list[i])
                print("predict person nums: {}".format(subset.shape[0]))
                res_dict = dict()
                res_dict['image_name'] = filename
                res_dict['keypoints'] = []
                for n in range(len(subset)):
                    for i in range(18):
                        index = int(subset[n][i])
                        if index == -1:
                            x, y, score = 0, 0, 0.0
                        else:
                            x, y, score = candidate[index][0:3]
                        res_dict['keypoints'].append(x)
                        res_dict['keypoints'].append(y)
                        res_dict['keypoints'].append(score)
                results_list.append(res_dict)    

        # save results
        if args.input[-1] == '/':
            args.input = args.input[:-1]
        json_name = os.path.split(args.model)[-1] + "_" + os.path.split(args.input)[-1] + "_opencv" + "_python_result.json"
        with open(os.path.join(output_dir, json_name), 'w') as jf:
            # json.dump(results_list, jf)
            json.dump(results_list, jf, indent=4, ensure_ascii=False)
        print("result saved in {}".format(os.path.join(output_dir, json_name)))

        cocoGt = COCO(args.gt_path)
        convert_to_coco(os.path.join(output_dir, json_name), cocoGt)
        print(os.path.join(output_dir, json_name))
        cocoDt = cocoGt.loadRes('temp.json')

        cocoEval = COCOeval(cocoGt, cocoDt, args.ann_type)
        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()

        print("mAP = {}".format(cocoEval.stats[0]))


def argsparser():
    parser = argparse.ArgumentParser(prog=__file__)
    parser.add_argument('--input', type=str, default='./datasets/coco/images/val2017', help='path of input')
    parser.add_argument('--gt_path', type=str, default='./datasets/coco/annotations/person_keypoints_val2017.json', help='path of label json')
    parser.add_argument('--model', type=str, default='./weights/body_pose_model.pt', help='path of model')
    parser.add_argument('--ann_type', type=str, default='keypoints', help='type of evaluation')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[184, 368], help='image (h, w)')
    args = parser.parse_args()
    args.weights = args.model
    return args

if __name__ == '__main__':
    args = argsparser()
    main(args)
    print('all done.')