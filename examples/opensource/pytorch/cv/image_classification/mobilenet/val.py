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
ROOT = FILE.parents[0] / 'pytorch-cifar100'  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.mobilenet import MobileNet
from utils import get_network, get_test_dataloader
from conf import settings

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, torchInfer

def parse_opt():
    parser = argparse.ArgumentParser(description='mobilenet')
    parser.add_argument('--model_path', type=str, required=True, default='', help='path to model')
    parser.add_argument('--weights', type=str, required=True, default='weights/mobilenet.pth', help='the weights file you want to test')
    parser.add_argument('--imgsz', type=int, default=[32, 32], help='image(h, w)')
    parser.add_argument('--b', type=int, default=1, help='batch size for dataloader')
    args = parser.parse_args()
    return args

def main(args):
    torch.set_grad_enabled(False)

    # initialize net
    use_lynxi = False
    use_torch = False
    model = None
    WEIGHTPTH = FILE.parents[0] / args.weights

    if 'Net_0' in args.model_path:
        print('use lynxi')
        use_lynxi = True
        model = lynxiInfer(args.model_path, cover_type=False)
       
    elif '.pth' in args.model_path:
        print('use torch')
        use_lynxi = False
        use_torch = True

        model = MobileNet()
        model.load_state_dict(torch.load(WEIGHTPTH, map_location=torch.device('cpu')))
        model.eval()

    else:
        raise ValueError('invalid model!')

    # testing dataset
    #data preprocessing + getting dataset from torchvision.datasets.CIFAR100
    cifar100_test_loader = get_test_dataloader(
        settings.CIFAR100_TRAIN_MEAN,
        settings.CIFAR100_TRAIN_STD,
        num_workers=4,
        batch_size=args.b,
    )

    # testing begin
    correct_1 = 0.0
    correct_5 = 0.0
    total = 0

    with torch.no_grad():
        for n_iter, (image, label) in enumerate(cifar100_test_loader):
            total += 1
            print("iteration: {}\ttotal {} iterations".format(total, len(cifar100_test_loader)))

            if use_lynxi:
                #preprocess inputs
                image = image.numpy().transpose([0, 2, 3, 1])
                image = image * np.array(settings.CIFAR100_TRAIN_STD)
                image = image + np.array(settings.CIFAR100_TRAIN_MEAN)
                image = image*255

                output = model(image.astype('uint8'))
                output = torch.tensor(output)
                output = torch.squeeze(output, dim=1)
                output = output.float()
            
            elif use_torch:
                output = model(image)

            _, pred = output.topk(5, 1, largest=True, sorted=True)
            
            label = label.view(-1, 1).expand(-1, pred.size(1))
            correct = pred.eq(label).float()

            #compute top 5 correct predictions
            correct_5 += correct[:, :5].sum()

            #compute top 1 correct prediction
            correct_1 += correct[:, :1].sum()
            
        top1 = (correct_1 / len(cifar100_test_loader.dataset)).item()
        top5 = (correct_5 / len(cifar100_test_loader.dataset)).item()
        # --------------------------------------------------------------------
        print("eval done!")
        print('--------------------------------------------------------')
        print("Top 1 err: ", top1 * 100, "%")
        print("Top 5 err: ", top5 * 100, "%")


if __name__ == "__main__":
    args = parse_opt()
    print(args)
    main(args)