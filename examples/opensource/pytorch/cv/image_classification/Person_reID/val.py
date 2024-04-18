# -*- coding: utf-8 -*-

from __future__ import print_function, division
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
import numpy as np
from torchvision import datasets, transforms
import time
import os
import scipy.io
import yaml
import math
from tqdm import tqdm
version =  torch.__version__
from pathlib import Path
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, pad_to_batch
sys.path.append('Person_reID_baseline_pytorch')

def parse_config(opt):
    ###load config###
    # load the training config
    config_path = os.path.join(opt.config_path)
    with open(config_path, 'r') as stream:
            config = yaml.load(stream, Loader=yaml.FullLoader) # for the new pyyaml via 'conda install pyyaml'
    opt.stride = config['stride']

    if 'nclasses' in config: # tp compatible with old config files
        opt.nclasses = config['nclasses']
    else: 
        opt.nclasses = 751 
    if 'ibn' in config:
        opt.ibn = config['ibn']
    if 'linear_num' in config:
        opt.linear_num = config['linear_num']
    return opt

######################################################################
# Load Data
# ---------
#
# We will use torchvision and torch.utils.data packages for loading the
# data.
#
def load_dat(opt):
    h, w = 256, 128
    data_transforms = transforms.Compose([
            transforms.Resize((h, w)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image_datasets = {x: datasets.ImageFolder(os.path.join(opt.test_dir,x) ,data_transforms) for x in ['gallery','query']}
    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=opt.batchsize,
                                                shuffle=False, num_workers=16) for x in ['gallery','query']}
    return image_datasets, dataloaders

######################################################################
# Load model
#---------------------------
def load_network(opt):
    from model import ft_net
    from utils import fuse_all_conv_bn
    network = ft_net(opt.nclasses, stride = opt.stride, ibn = opt.ibn, linear_num=opt.linear_num)
    network.load_state_dict(torch.load(opt.model_path))
    network.classifier.classifier = nn.Sequential()

    # Change to test mode
    network = network.eval()
    network = fuse_all_conv_bn(network)
    return network

######################################################################
# Extract feature
# ----------------------
#
# Extract feature from  a trained model.
#
def fliplr(img):
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def pre_poccess_lynxi(image):
    image = image.numpy().transpose((0,2,3,1))
    image = image * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    image = (image*255).astype('uint8')
    return image

def extract_feature(model,dataloaders, use_lynxi):
    #features = torch.FloatTensor()
    # count = 0
    pbar = tqdm()
    for iter, data in enumerate(dataloaders):
        img, label = data
        n, c, h, w = img.size()
        pbar.update(n)
        ff = torch.FloatTensor(n,opt.linear_num).zero_()

        for i in range(2):
            if(i==1):
                img = fliplr(img)
            if use_lynxi:
                input_img, valid_batch = pad_to_batch(pre_poccess_lynxi(img), infer_model.batch_size)
                outputs = model(input_img)[0][:valid_batch]
                outputs = torch.from_numpy(outputs)
            else:
                input_img = img
                outputs = model(input_img) 
            ff += outputs
        fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
        ff = ff.div(fnorm.expand_as(ff))
        
        if iter == 0:
            features = torch.FloatTensor( len(dataloaders.dataset), ff.shape[1])
        #features = torch.cat((features,ff.data.cpu()), 0)
        start = iter*opt.batchsize
        end = min( (iter+1)*opt.batchsize, len(dataloaders.dataset))
        features[ start:end, :] = ff
    pbar.close()
    return features

def get_id(img_path):
    camera_id = []
    labels = []
    for path, v in img_path:
        #filename = path.split('/')[-1]
        filename = os.path.basename(path)
        label = filename[0:4]
        camera = filename.split('c')[1]
        if label[0:2]=='-1':
            labels.append(-1)
        else:
            labels.append(int(label))
        camera_id.append(int(camera[0]))
    return camera_id, labels

def eval_result(opt, query_feature, gallery_feature, image_datasets):
    # Save to Matlab for check
    gallery_path = image_datasets['gallery'].imgs
    query_path = image_datasets['query'].imgs
    gallery_cam,gallery_label = get_id(gallery_path)
    query_cam,query_label = get_id(query_path)
    result = {
        'gallery_f':gallery_feature.numpy(),
        'gallery_label':gallery_label,
        'gallery_cam':gallery_cam,
        'query_f':query_feature.numpy(),
        'query_label':query_label,
        'query_cam':query_cam
        }
    scipy.io.savemat('pytorch_result.mat',result)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--test_dir',default='../Market/pytorch',type=str, help='./test_data')
    parser.add_argument('--model_path',default='./model/ft_ResNet50/ft_ResNet50_last.pth',type=str, help='pth')
    parser.add_argument('--config_path',default='./model/ft_ResNet50/opts.yaml',type=str, help='config')
    parser.add_argument('--name', default='ft_ResNet50', type=str, help='save model path')
    parser.add_argument('--batchsize', default=256, type=int, help='batchsize')
    parser.add_argument('--linear_num', default=512, type=int, help='feature dimension: 512 or default or 0 (linear=False)')
    parser.add_argument('--multi', action='store_true', help='use multiple query' )
    parser.add_argument('--ibn', action='store_true', help='use ibn.' )
    parser.add_argument('--device', type=int, default=0, help='apu device')
    opt = parser.parse_args()
    
    opt = parse_config(opt)
    image_datasets, dataloaders = load_dat(opt)
    
    if 'Net_0' in opt.model_path:
        infer_model = lynxiInfer(opt.model_path, opt.device)
        use_lynxi = True
    else:
        infer_model = load_network(opt)
        use_lynxi = False
    # Extract feature
    since = time.time()
    with torch.no_grad():
        gallery_feature = extract_feature(infer_model,dataloaders['gallery'], use_lynxi)
        query_feature = extract_feature(infer_model,dataloaders['query'], use_lynxi)
    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.2f}s'.format(time_elapsed // 60, time_elapsed % 60))
    eval_result(opt, query_feature, gallery_feature, image_datasets)
