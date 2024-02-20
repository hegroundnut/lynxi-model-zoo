import os
import sys
import paddle
import platform
import time
import math
import cv2
import numpy as np
from tqdm import tqdm

from pathlib import Path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'PaddleOCR'  # PaddleOCR root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from ppocr.data import build_dataloader
from ppocr.postprocess import build_post_process
from ppocr.metrics import build_metric
from ppocr.data.imaug.operators import NormalizeImage
import tools.program as program
from excuter import lynxiInfer, onnxInfer, pad_to_batch
rec_imgsz = [3, 48, 320]

def resize_img_ratio(img,
                    image_shape,
                    padding=True,
                    interpolation=cv2.INTER_LINEAR):
    imgC, imgH, imgW = image_shape
    h = img.shape[0]
    w = img.shape[1]
    if not padding:
        resized_image = cv2.resize(
            img, (imgW, imgH), interpolation=interpolation)
        resized_w = imgW
    else:
        ratio = w / float(h)
        if math.ceil(imgH * ratio) > imgW:
            resized_w = imgW
        else:
            resized_w = int(math.ceil(imgH * ratio))
        resized_image = cv2.resize(img, (resized_w, imgH))
    padding_im = np.full((imgH, imgW, imgC), 128, dtype=np.uint8)
    padding_im[:, 0:resized_w, :] = resized_image
    return padding_im

def norm_img_rec(img, mean=0.0, std=1.0):
    img = img.astype('float32')
    img -= mean
    img /= std
    return img

def multi_batch_loader(valid_dataloader,
                       batch_size,
                    ):
    batch_list = []
    for batch in valid_dataloader:
        batch_list.append(batch)
        if len(batch_list) == batch_size:
            yield batch_list
            batch_list = []

    if len(batch_list) > 0:
        yield batch_list

def eval_fun(model,
         valid_dataloader,
         post_process_class,
         eval_class,
         model_type=None,
         frame_type=None,
         mean=0.0,
         std=1.0,
         ):
    assert frame_type in ['onnx', 'lyngor'], print(f'invalid frame {frame_type}')

    batch_size = 1
    if frame_type == 'lyngor':
        batch_size = model.batch_size
    with paddle.no_grad():
        total_frame = 0.0
        total_time = 0.0
        pbar = tqdm(
            total=len(valid_dataloader),
            desc='eval model:',
            position=0,
            leave=True)
        max_iter = len(valid_dataloader) - 1 if platform.system(
        ) == "Windows" else len(valid_dataloader)
        sum_images = 0
        norm_det = None
        if model_type == 'det':
            norm_det = NormalizeImage(
                scale=1./255,
                mean=mean,
                std=std,
                order='hwc',
                )
        for batch_list in multi_batch_loader(valid_dataloader, batch_size):
            start = time.time()
            if model_type == 'det':
                if frame_type=='onnx':
                    batch = batch_list[0]
                    images = batch[0]
                    data={'image': images.numpy()[0]}
                    data = norm_det(data)
                    images = np.expand_dims(data['image'].transpose((2, 0, 1)), axis=0)
                    outputs = model(images)
                    preds = {'maps': outputs[0]}
                    post_result = post_process_class(preds, batch[1].numpy())
                if frame_type=='lyngor':
                    batch_in = []
                    batch_ratio = []
                    for nn_batch in batch_list:
                        batch_in.append(nn_batch[0].numpy())
                        batch_ratio.append(nn_batch[1].numpy())
                    batch_in = np.concatenate(batch_in)
                    batch_ratio = np.concatenate(batch_ratio)
                    batch_in, valid_batch = pad_to_batch(batch_in, batch_size)
                    outputs = model(batch_in)
                    preds = {'maps': outputs[0][:valid_batch]}
                    post_result = post_process_class(preds, batch_ratio)

            elif model_type == 'rec':
                if frame_type=='onnx':
                    batch = batch_list[0]
                    images = batch[0]
                    images = resize_img_ratio(images.numpy()[0], rec_imgsz)
                    images = np.expand_dims(norm_img_rec(images, mean, std).transpose((2, 0, 1)), axis=0)
                    preds = model(images)
                    post_result = post_process_class(preds, batch[1].numpy())
                elif frame_type=='lyngor':
                    batch_in = []
                    batch_ratio = []
                    for nn_batch in batch_list:
                        images = resize_img_ratio(nn_batch[0].numpy()[0], rec_imgsz)
                        batch_in.append(images)
                        batch_ratio.append(nn_batch[1].numpy())
                    batch_in = np.stack(batch_in)
                    batch_ratio = np.concatenate(batch_ratio)

                    batch_in, valid_batch = pad_to_batch(batch_in, batch_size)

                    preds = model(batch_in)
                    post_result = post_process_class(preds, batch_ratio)

            for ii, batch in enumerate(batch_list):
                batch_numpy = []
                for item in batch:
                    if isinstance(item, paddle.Tensor):
                        batch_numpy.append(item.numpy())
                    else:
                        batch_numpy.append(item)
                # Obtain usable results from post-processing methods
                total_time += time.time() - start
                # Evaluate the results of the current batch
                if model_type == 'det':
                    eval_class([post_result[ii]], batch_numpy)
                elif model_type == 'rec':
                    eval_class([[post_result[0][ii]], [post_result[1][ii]]], batch_numpy)

                pbar.update(1)
                total_frame += 1
                sum_images += 1
        # Get final metric，eg. acc or hmean
        metric = eval_class.get_metric()

    pbar.close()
    metric['fps'] = total_frame / total_time
    return metric

def main():
    global_config = config['Global']
    # build dataloader
    valid_dataloader = build_dataloader(config, 'Eval', device, logger)

    # build post process
    post_process_class = build_post_process(config['PostProcess'],
                                            global_config)
    # 添加配置信息
    model_path = global_config.get('model_path')
    mean = global_config.get('mean')
    mean = mean if type(mean)==float else list(map(float, mean.split(',')))
    std = global_config.get('std')
    std = std if type(std)==float else list(map(float, std.split(',')))

    # build model
    # for rec algorithm
    if hasattr(post_process_class, 'character'):
        char_num = len(getattr(post_process_class, 'character'))
        if config['Architecture']["algorithm"] in ["Distillation",
                                                   ]:  # distillation model
            for key in config['Architecture']["Models"]:
                if config['Architecture']['Models'][key]['Head'][
                        'name'] == 'MultiHead':  # for multi head
                    out_channels_list = {}
                    if config['PostProcess'][
                            'name'] == 'DistillationSARLabelDecode':
                        char_num = char_num - 2
                    out_channels_list['CTCLabelDecode'] = char_num
                    out_channels_list['SARLabelDecode'] = char_num + 2
                    config['Architecture']['Models'][key]['Head'][
                        'out_channels_list'] = out_channels_list
                else:
                    config['Architecture']["Models"][key]["Head"][
                        'out_channels'] = char_num
        elif config['Architecture']['Head'][
                'name'] == 'MultiHead':  # for multi head
            out_channels_list = {}
            if config['PostProcess']['name'] == 'SARLabelDecode':
                char_num = char_num - 2
            out_channels_list['CTCLabelDecode'] = char_num
            out_channels_list['SARLabelDecode'] = char_num + 2
            config['Architecture']['Head'][
                'out_channels_list'] = out_channels_list
        else:  # base rec model
            config['Architecture']["Head"]['out_channels'] = char_num

    extra_input_models = [
        "SRN", "NRTR", "SAR", "SEED", "SVTR", "VisionLAN", "RobustScanner"
    ]
    extra_input = False
    if config['Architecture']['algorithm'] == 'Distillation':
        for key in config['Architecture']["Models"]:
            extra_input = extra_input or config['Architecture']['Models'][key][
                'algorithm'] in extra_input_models
    else:
        extra_input = config['Architecture']['algorithm'] in extra_input_models

    if "model_type" in config['Architecture'].keys():
        if config['Architecture']['algorithm'] == 'CAN':
            model_type = 'can'
        else:
            model_type = config['Architecture']['model_type']
    else:
        model_type = None

    # build metric
    eval_class = build_metric(config['Metric'])


    frame_type = None
    # import onnxruntime as ort
    if '.onnx' in model_path:
        print('start val onnx model!')
        if not os.path.exists(model_path):
            raise ValueError("not find model file path {}".format(
                model_path))
        frame_type = 'onnx'
        # model = ort.InferenceSession(model_path)
        model = onnxInfer(model_path)
        
    if 'Net_0' in model_path:
        print('start val lyngor model!')
        if not os.path.exists(model_path):
            raise ValueError("not find model file path {}".format(
                model_path))
        frame_type = 'lyngor'
        model = lynxiInfer(model_path)

    # start eval
    metric = eval_fun(model,
                      valid_dataloader,
                      post_process_class,
                      eval_class,
                      model_type,
                      frame_type,
                      mean,
                      std,
                      )
    logger.info('metric eval ***************')
    for k, v in metric.items():
        logger.info('{}:{}'.format(k, v))


if __name__ == '__main__':
    config, device, logger, vdl_writer = program.preprocess()
    main()
