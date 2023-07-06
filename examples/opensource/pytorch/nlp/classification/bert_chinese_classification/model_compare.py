import torch
import lyngor
import numpy as np
import tqdm
import argparse

from torch.nn.functional import mse_loss

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lyngor_model_path', type=str, default='', help='lyngor model path')
    parser.add_argument('--torch_model_path', type=str, default='', help='torch model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--max_seq_length', type=int, default=128, help='The max length of input sequence!')
    args = parser.parse_args()
    return args

def compute_mse(lynxi_out, framework_out):
    mse_diff = mse_loss(torch.from_numpy(lynxi_out), torch.from_numpy(framework_out)).item()
    return mse_diff

def get_torch_model(torch_model_path):
    model = torch.load(torch_model_path, map_location='cpu')
    model.eval()
    return model

def get_lyngor_model(lyngor_model_path):
    DLModel = lyngor.loader.load(path=lyngor_model_path, PDT=False)
    return DLModel

def model_compare(lyngor_model, torch_model, seq_length=128, batch_size=1, num_loop=1):
    mse_dif = 0.0
    for n in range(num_loop):
        input_ids = np.random.randint(0, 4096, (batch_size, seq_length), dtype=np.int64)
        attention_mask = np.random.randint(0, 2, (batch_size, seq_length), dtype=np.int64)
        token_type_ids = np.random.randint(0, 2, (batch_size, seq_length), dtype=np.int64)

        input_data_lyn = {'input_ids': input_ids.astype("int16"),
                      'attention_mask': attention_mask.astype("int16"),
                      'token_type_ids': token_type_ids.astype("int16"),
                      }
        lyngor_model.run(**input_data_lyn)

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)
        predicted = torch_model(input_ids, attention_mask, token_type_ids)

        result_lyn = lyngor_model.get_output()[0].astype(np.float32)
        result_pt = predicted.detach().numpy()

        mse_dif += compute_mse(result_lyn, result_pt)
    return mse_dif / num_loop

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
        )

    print('The mse diff: ', mse_dif)

# python3 model_compare.py --torch_model_path weights/bert_chinese_classification.pth --lyngor_model_path runtime/Lyngor_v1.10.0_2023020009/bert_chinese_classification_apu_b1_sl128_c3_iint16_ofloat16_0000/Net_0/ --max_seq_length 128
