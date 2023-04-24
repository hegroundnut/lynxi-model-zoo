import os
import argparse
import scipy.io
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# from sklearn.exceptions import UndefinedMetricWarning
from tqdm import tqdm
import numpy as np

from pathlib import Path
import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer, torchInfer

ROOT = FILE.parents[0] / 'Person-Attribute-Recognition-MarketDuke'  # Person-Attribute-Recognition-MarketDuke root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative
from datafolder.folder import Val_Dataset
from net import get_model

######################################################################
# Settings
# ---------
dataset_dict = {
    'market'  :  'Market-1501',
    'duke'  :  'DukeMTMC-reID',
}
num_cls_dict = { 'market':30, 'duke':23 }
num_ids_dict = { 'market':751, 'duke':702 }

def parser_args():
    ######################################################################
    # Argument
    # ---------
    parser = argparse.ArgumentParser(description='Testing')
    parser.add_argument('--data-path', default='./datasets/', type=str, help='path to the dataset')
    parser.add_argument('--weight', default='', type=str, help='model')
    parser.add_argument('--dataset', default='market', type=str, help='dataset')
    parser.add_argument('--backbone', default='resnet50', type=str, help='model')
    parser.add_argument('--batch-size', default=1, type=int, help='batch size')
    parser.add_argument('--num-workers', default=0, type=int, help='num_workers')
    parser.add_argument('--print-table',action='store_true', help='print results with table format')
    parser.add_argument('--use-id', action='store_true', help='use identity loss')
    args = parser.parse_args()

    assert args.dataset in ['market', 'duke']
    assert args.backbone in ['resnet50', 'resnet34', 'resnet18', 'densenet121']

    return args

######################################################################
# Function
# ---------
def get_dataloader(args):
    dataset_name = dataset_dict[args.dataset]
    image_datasets = {}
    image_datasets['gallery'] = Val_Dataset(args.data_path, dataset_name=dataset_name, query_gallery='gallery')
    image_datasets['query'] = Val_Dataset(args.data_path, dataset_name=dataset_name, query_gallery='query')
    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=args.batch_size,
                                                 shuffle=True, num_workers=args.num_workers)
                  for x in ['gallery', 'query']}
    return dataloaders


def check_metric_vaild(y_pred, y_true):
    if y_true.min() == y_true.max() == 0:   # precision
        return False
    if y_pred.min() == y_pred.max() == 0:   # recall
        return False
    return True

def eva_func(preds_tensor, labels_tensor, attribute_list, print_table=False):

    # Evaluation.
    accuracy_list = []
    precision_list = []
    recall_list = []
    f1_score_list = []
    average_precision = 0.0
    average_recall = 0.0
    average_f1score = 0.0
    valid_count = 0
    for i, name in enumerate(attribute_list):
        y_true, y_pred = labels_tensor[:, i], preds_tensor[:, i]
        accuracy_list.append(accuracy_score(y_true, y_pred))
        if check_metric_vaild(y_pred, y_true):    # exclude ill-defined cases
            precision_list.append(precision_score(y_true, y_pred, average='binary'))
            recall_list.append(recall_score(y_true, y_pred, average='binary'))
            f1_score_list.append(f1_score(y_true, y_pred, average='binary'))
            average_precision += precision_list[-1]
            average_recall += recall_list[-1]
            average_f1score += f1_score_list[-1]
            valid_count += 1
        else:
            precision_list.append(-1)
            recall_list.append(-1)
            f1_score_list.append(-1)

    average_acc = np.mean(accuracy_list)
    average_precision = average_precision / valid_count
    average_recall = average_recall / valid_count
    average_f1score = average_f1score / valid_count

    if print_table:
        from prettytable import PrettyTable
        table = PrettyTable(['attribute', 'accuracy', 'precision', 'recall', 'f1 score'])
        for i, name in enumerate(attribute_list):
            table.add_row([name,
                '%.3f' % accuracy_list[i],
                '%.3f' % precision_list[i] if precision_list[i] >= 0.0 else '-',
                '%.3f' % recall_list[i] if recall_list[i] >= 0.0 else '-',
                '%.3f' % f1_score_list[i] if f1_score_list[i] >= 0.0 else '-',
                ])
        print(table)

    return average_acc, average_precision, average_recall, average_f1score

def run_val(args):
    ######################################################################
    # Load Data
    # ---------
    # Note that we only perform evaluation on gallery set.
    test_loader = get_dataloader(args)['gallery']

    attribute_list = test_loader.dataset.labels()
    num_label = len(attribute_list)
    num_sample = len(test_loader.dataset)
    num_id = num_ids_dict[args.dataset]

    ######################################################################
    # Model
    # ---------
    use_torch = False
    use_apu = False
    model = None

    if 'Net_0' in args.weight:
        use_apu = True
        model = lynxiInfer(args.weight)
    elif 'torchscript' in args.weight:
        use_apu = False
        use_torch = False
        model = torchInfer(args.weight)
    elif '.pt' in args.weight:
        use_apu = False
        use_torch = True

        model_name = '{}_nfc_id'.format(args.backbone) if args.use_id else '{}_nfc'.format(args.backbone)
        model = get_model(model_name, num_label, use_id=args.use_id, num_id=num_id)
        model.load_state_dict(torch.load(args.weight))
        model.eval()  # Set model to evaluate mode


    ######################################################################
    # Testing
    # ---------
    preds_tensor = np.empty(shape=[0, num_label], dtype=np.byte)   # shape = (num_sample, num_label)
    labels_tensor = np.empty(shape=[0, num_label], dtype=np.byte)   # shape = (num_sample, num_label)

    # Iterate over data.
    with torch.no_grad():
        for images, labels, ids, file_name in tqdm(test_loader):
            # print(images.shape)
            # forward
            if len(images.shape) == 3:
                input_ = images[None]
            else:
                input_ = images
            if not use_apu:
                input_ = input_.float()
                # norm
                input_ = input_ / 255.  # ToTensor
                input_ = (input_ - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])

                input_ = input_.permute(0, 3, 1, 2)   # nhwc -> nchw
            else:
                input_ = input_.numpy()

            if not args.use_id:
                pred_label = model(input_)
            else:
                pred_label, _ = model(input_)

            if not use_torch:
                pred_label = torch.from_numpy(pred_label[0])

            preds = torch.gt(pred_label, torch.ones_like(pred_label)/2)
            # transform to numpy format
            labels = labels.cpu().numpy()
            preds = preds.cpu().numpy()
            # append
            preds_tensor = np.append(preds_tensor, preds, axis=0)
            labels_tensor = np.append(labels_tensor, labels, axis=0)

    average_acc, average_precision, average_recall, average_f1score = eva_func(preds_tensor, labels_tensor, attribute_list, print_table=args.print_table)

    return average_acc, average_precision, average_recall, average_f1score

if __name__ == '__main__':
    opt = parser_args()

    average_acc, average_precision, average_recall, average_f1score = run_val(opt)

    print("{} result: ".format(opt.weight))
    print('Average accuracy: {:.4f}'.format(average_acc))
    # print('Average precision: {:.4f}'.format(average_precision))
    # print('Average recall: {:.4f}'.format(average_recall))
    print('Average f1 score: {:.4f}'.format(average_f1score))
