import sys, os
import ast
import tqdm
import torch
import argparse
import configparser

import lyngor as lyn
import numpy as np

from pathlib import Path

FILE = Path(__file__).resolve()

ROOT = FILE.parents[0]

if str(ROOT / 'STSGCN_Pytorch') not in sys.path:
    sys.path.append(str(ROOT / 'STSGCN_Pytorch'))

if str(ROOT.parents[5] / 'python') not in sys.path:
    sys.path.append(str(ROOT.parents[5] / 'python'))

from excuter import lynxiInfer, pad_to_batch

from utils import load_model, get_dataloader, metric

ROOT = Path(os.path.relpath(ROOT / 'STSGCN_Pytorch', Path.cwd()))

def get_lyngor_model(lyngor_model_path):
    DLModel = lynxiInfer(lyngor_model_path)

    return DLModel

def get_torch_model(torch_model_path, model_config):
    model = load_model(torch_model_path, model_config)

    return model

def run_lyn_model(lyn_model, dataloader):
    outputs = []
    batch_size = lyn_model.batch_size

    # apu推理
    for iter, (x, y) in tqdm.tqdm(enumerate(dataloader['test_loader'].get_iterator())):
        testx = dataloader['scaler'].inverse_transform(x).astype('float32')

        tmp_in, valid_batch = pad_to_batch(testx, batch_size)
        preds = lyn_model(tmp_in)[0][:valid_batch]

        outputs.append(preds)
    predicted = np.concatenate(outputs,axis=0)

    return predicted

def run_pth_model(pth_model, dataloader):
    outputs = []

    # cpu推理
    for iter, (x, y) in tqdm.tqdm(enumerate(dataloader['test_loader'].get_iterator())):
        testx = torch.Tensor(x)

        with torch.no_grad():
            preds = pth_model(testx)
            outputs.append(preds)
    predicted = torch.cat(outputs, dim=0).cpu().numpy()

    return predicted

def run_val(model_path, model_config, batch_size=1):
    modelConfig = configparser.ConfigParser()
    modelConfig.read(model_config)

    if 'Net_0' in model_path:
        use_lynxi = True
        model = get_lyngor_model(model_path)
        batch_size = model.batch_size
    elif 'pth' in model_path:
        use_lynxi = False
        model = get_torch_model(model_path, model_config)
    else:
        raise ValueError('invalid model!')
    
    dataloader = get_dataloader(model_config, batch_size)
    scaler = dataloader['scaler']
    
    if use_lynxi:
        predicted = run_lyn_model(model, dataloader)
    else:
        predicted = run_pth_model(model, dataloader)

    
    truths = dataloader['y_test'][..., 0]

    predicted = predicted[:truths.shape[0], ...]

    amae = []
    amape = []
    armse = []

    for t in range(ast.literal_eval(modelConfig['model']['horizon'])):
        pred = scaler.inverse_transform(predicted[:, t, :])
        truth = truths[:, t, :]

        mae, mape, rmse = metric(torch.from_numpy(pred), torch.from_numpy(truth))
        logs = '模型在测试集上对 horizon: {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'

        print(logs.format(t+1, mae, mape, rmse))
        
        amae.append(mae)
        amape.append(mape)
        armse.append(rmse)
    
    return [amae, amape,armse]

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--model_config', type=str, default='', help='model config path(s)')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    opt = parser_args()
    print(opt)

    results = run_val(
        opt.model,
        opt.model_config,
        opt.batch_size
    )

    logs = '总平均测试结果, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
    print(logs.format(np.mean(results[0]), np.mean(results[1]), np.mean(results[2])))