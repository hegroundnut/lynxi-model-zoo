import torch
import lyngor
import numpy as np
import tqdm
import argparse
from transformers import BertModel 

from torch.nn.functional import mse_loss
from pathlib import Path
import sys
FILE = Path(__file__).resolve()
PYTHON_COMMON_ROOT = FILE.parents[5] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH
from excuter import lynxiInfer

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lyngor_model_path', type=str, default='', help='lyngor model path')
    parser.add_argument('--torch_model_path', type=str, default='', help='torch model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--max_seq_length', type=int, default=128, help='The max length of input sequence!')
    parser.add_argument('--max_token_index', type=int, default=30522, help='The max length of input sequence!')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):
    mse_diff = mse_loss(torch.from_numpy(lynxi_out), torch.from_numpy(framework_out)).item()
    return mse_diff

def get_torch_model(torch_model_path):
    model = BertModel.from_pretrained(opt.torch_model_path)
    model.config.return_dict = False
    model.eval()
    return model

def get_lyngor_model(lyngor_model_path):
    model = lynxiInfer(model_path=lyngor_model_path)
    return model

def model_compare(lyngor_model, torch_model, max_token_index, seq_length=128, batch_size=1, num_loop=1):
    mse_dif = 0.0

    for n in range(num_loop):
        input_ids = np.random.randint(0, max_token_index, (batch_size, seq_length), dtype=np.int16)
        attention_mask = np.random.randint(0, 2, (batch_size, seq_length), dtype=np.int16)
        token_type_ids = np.random.randint(0, 2, (batch_size, seq_length), dtype=np.int16)
        
        tmp_input = np.concatenate([input_ids, token_type_ids, attention_mask])
        lyn_out = lyngor_model(tmp_input)

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)
        predicted = torch_model(input_ids, attention_mask, token_type_ids)

        gap = 0.0
        for i in range(len(lyn_out)):
            gap += compute_mse(lyn_out[i], predicted[i].detach().numpy())

        mse_dif += (gap/len(lyn_out))
    return (mse_dif/num_loop)

if __name__ =='__main__':
    opt = parser_args()

    num_loop = 1000
    torch_model = get_torch_model(opt.torch_model_path)
    lyngor_model = get_lyngor_model(opt.lyngor_model_path)

    mse_dif = model_compare(
        lyngor_model=lyngor_model,
        torch_model=torch_model,
        num_loop=num_loop,
        batch_size=opt.batch_size,
        seq_length=opt.max_seq_length,
        max_token_index=opt.max_token_index,
        )

    print('The mse diff: ', mse_dif)
      