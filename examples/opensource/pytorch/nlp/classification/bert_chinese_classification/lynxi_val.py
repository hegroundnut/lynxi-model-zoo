import torch
import lyngor as lyn
import numpy as np
import argparse
from transformers import BertTokenizer

def get_lyngor_model(lyngor_model_path):
    DLModel = lyn.loader.load(path=lyngor_model_path, PDT=False)
    return DLModel

def get_torch_model(torch_model_path):
    model = torch.load(torch_model_path, map_location='cpu')
    model.eval()
    return model

def get_label_dict(labels):
    num2name = {}
    name2num = {}
    for i, name in enumerate(labels):
        num2name[i] = name
        name2num[name] = i
    return name2num, num2name

def cal_accuracy(gt_labels, pre_labels):
    assert len(gt_labels) == len(pre_labels)
    num_sample = len(gt_labels)
    acc_num = 0
    for i in range(num_sample):
        if gt_labels[i] == pre_labels[i]:
            acc_num += 1
    return acc_num/num_sample if num_sample != 0 else 0

def load_data(data_path, label_dict=None):
    label_list = []
    text_list = []
    for line in open(data_path):
        label, text = line.strip().split('\t')
        if label_dict is not None:
            label_list.append(label_dict[label])
        text_list.append(text)
    return label_list, text_list

def run_lyn_model(lyn_model, text, tokenizer):
    token = tokenizer(text, add_special_tokens=True, padding='max_length', truncation=True, max_length=128)
    input_ids = np.array(token['input_ids'], dtype=np.int16)
    attention_mask = np.array(token['attention_mask'], dtype=np.int16)
    token_type_ids = np.array(token['token_type_ids'], dtype=np.int16)
    input_data = {'input_ids': input_ids,
                  'attention_mask': attention_mask,
                  'token_type_ids': token_type_ids}
    # apu推理
    lyn_model.run(**input_data)
    result = lyn_model.get_output()[0].astype("float32")
    pred_class = np.argmax(result, axis=1)
    return pred_class

def run_pt_model(pt_model, text, tokenizer):
    token = tokenizer(text, add_special_tokens=True, padding='max_length', truncation=True, max_length=512)
    input_ids = token['input_ids']
    attention_mask = token['attention_mask']
    token_type_ids = token['token_type_ids']

    input_ids = torch.tensor(input_ids, dtype=torch.long)
    attention_mask = torch.tensor(attention_mask, dtype=torch.long)
    token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)

    predicted = pt_model(
        input_ids,
        attention_mask,
        token_type_ids,
    )
    pred_label = torch.argmax(predicted, dim=1).numpy()
    return pred_label

def run_val(model_path, data_path, batch_size=4, label_dict=None):
    if 'Net_0' in model_path:
        use_lynxi = True
        model = get_lyngor_model(model_path)
    elif 'pt' in model_path:
        use_lynxi = False
        model = get_torch_model(model_path)
    else:
        raise ValueError('invalid model!')

    labels, texts = load_data(data_path, label_dict)
    assert len(labels) == len(texts)
    sample_num = len(labels)
    tokenizer = BertTokenizer.from_pretrained('./json_files')
    predicts = []
    for index in range(0, sample_num, batch_size):
        if use_lynxi:
            p = run_lyn_model(model, texts[index: index+batch_size], tokenizer)
        else:
            p = run_pt_model(model, texts[index: index+batch_size], tokenizer)
        predicts.extend(p)
    acc_rate = cal_accuracy(labels, predicts)
    return acc_rate

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='', help='model path')
    parser.add_argument('--device', type=int, default=0, help='apu device')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--dataset_path', type=str, default='', help='dataset root path')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    opt = parser_args()
    labels = ['体育', '娱乐', '家居', '房产', '教育', '时尚', '时政', '游戏', '科技', '财经']
    label_dict, _ = get_label_dict(labels)
    acc_rate = run_val(
        opt.model,
        opt.dataset_path,
        batch_size=opt.batch_size,
        label_dict=label_dict,
    )
    print('accuracy is {}'.format(acc_rate*100))

