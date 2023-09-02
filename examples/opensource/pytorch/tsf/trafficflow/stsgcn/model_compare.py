import sys, os
import torch
import argparse
import lyngor as lyn
import numpy as np
from pathlib import Path

FILE = Path(__file__).resolve()

ROOT = FILE.parents[0]

if str(ROOT / 'STSGCN_Pytorch') not in sys.path:
    sys.path.append(str(ROOT / 'STSGCN_Pytorch'))

if str(ROOT.parents[5] / 'python') not in sys.path:
    sys.path.append(str(ROOT.parents[5] / 'python'))

from excuter import lynxiInfer

from utils import load_model, get_dataloader, get_inputs_dict

ROOT = Path(os.path.relpath(ROOT / 'STSGCN_Pytorch', Path.cwd()))

def compute_mae(result_lyn, result_pt):
    mae = np.abs(np.subtract(result_lyn, result_pt).astype('float32'))
    return np.mean(mae)

def get_lyngor_model(lyngor_model_path):
    DLModel = lynxiInfer(lyngor_model_path)

    return DLModel

def get_torch_model(torch_model_path, model_config):
    model = load_model(torch_model_path, model_config)

    return model

@torch.no_grad()
def model_compare(lyngor_model, torch_model, model_config, batch_size=1, num_loop=1):
    mae_dif = 0.0
    scaler = get_dataloader(model_config, batch_size)['scaler']

    for n in range(num_loop):
        input_ids = np.random.randint(0, 100, get_inputs_dict(model_config)['data'], dtype=np.int32)

        input_data_lyn = input_ids.astype('float32')
        
        input_ids = scaler.transform(input_ids)     
        input_ids = torch.Tensor(input_ids)
        predicted = torch_model(input_ids)

        result_lyn = lyngor_model(input_data_lyn)[0]

        result_pt = predicted.detach().numpy()

        mae_dif += compute_mae(result_lyn, result_pt)     
    return mae_dif / num_loop

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', type=str, default='', help='model config path(s)')
    parser.add_argument('--model', type=str, default='', help='lyngor model path')
    parser.add_argument('--torchmodel', type=str, default='', help='torch model path')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    opt = parser_args()

    torch_model = get_torch_model(opt.torchmodel, opt.model_config)
    lyngor_model = get_lyngor_model(opt.model)

    mae_dif = model_compare(lyngor_model, torch_model, opt.model_config, opt.batch_size, num_loop=100)

    print('The mae diff: ', mae_dif)