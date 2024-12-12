# PaddleOCR
本例子用于展示`PaddleOCR`模型转换示例，此项目包括三个模型，分别为文本检测模型、方向分类模型和文本识别模型。
[仓库链接](https://gitee.com/paddlepaddle/PaddleOCR.git)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，另需安装`paddlepaddle`。本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 文本检测模型使用流程
### 2.1 下载源代码

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）
请根据`config`文件夹下`det config`文件中`code_url`下载代码到当前目录，请保留代码`git`并合入`patch`。

``` shell
# 请先进入代码目录之后再进行后续操作
# 该部分内容包含在run.sh中的check_code部分，如果想自己手动分步执行各个流程，请先手动执行打patch操作！！！
# 首次执行之后，后面可跳过本步骤
# 切换到patch指定提交
git checkout 15d7ef576561ffa7330ea639324e784f5bc43590
# 合入patch修改
git am ../patch/0001-ocr-patch-v2.patch --ignore-whitespace
# 如果运行失败请查看错误log，咨询相关开发人员
```

### 2.2 下载模型与数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下`det config`文件中`model_url`和`dataset_url`
``` shell
# 下载目标检测数据集
# 新建文件夹 ${SAMPLE_ROOT}/datasets/text_localization/ch4_test_images
# 请根据dataset_url链接下载 ch4_test_images.zip 并解压至路径 datasets/text_localization/ch4_test_images
# 请根据dataset_url链接下载 test_icdar2015_label.txt 至路径 datasets/text_localization

# 请根据model_url下载原始模型
# 推荐将下载到的 ch_PP-OCRv3_det_infer.tar 放在${SAMPLE_ROOT}/weights目录并解压。
# 在weights目录下执行下方指令转为onnx模型，此过程需预先安装 paddle2onnx

paddle2onnx --model_dir ch_PP-OCRv3_det_infer \
            --model_filename inference.pdmodel \
            --params_filename inference.pdiparams \
            --save_file paddleOCRv3_det.onnx \
            --opset_version 10 \
            --input_shape_dict="{'x':[-1,3,-1,-1]}" \
            --enable_onnx_checker True
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.7章节）

``` bash
bash run.sh -f ./config/user_det.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# 编译非量化模式
python3 lynxi_model_build.py --model ${model} \
                             --model_type ONNX \
                             --imgsz 736 1280 \
                             --mean 109.125 102.6 91.35 \
                             --variance 51.525 50.4 50.625 \
                             --input_nodes x
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${name}为编译生成物
python3 model_compare.py --model $name \
                         --onnxmodel $onnx_model \
                         --mean 109.125 102.6 91.35 \
                         --variance 51.525 50.4 50.625   \
                         --imgsz 736 1280
```
### 2.6 数据集精度验证

``` bash
# 先验证原始模型
# ${runtime_dataset_root}指text_localization数据集目录
# ${name}指待验证lyngor模型
# ${runtime_model_path}指onnx模型

python3 lynxi_val.py -c PaddleOCR/configs/det/det_mv3_db.yml \
                     -o Global.model_path=${runtime_model_path} \
                        Global.mean=0.485,0.456,0.406 \
                        Global.std=0.229,0.224,0.225 \
                        PostProcess.box_thresh=0.5 \
                        PostProcess.unclip_ratio=1.5 \
                        Eval.dataset.data_dir=${runtime_dataset_root} \
                        Eval.dataset.label_file_list=${runtime_dataset_root}'/test_icdar2015_label.txt'

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py -c PaddleOCR/configs/det/det_mv3_db.yml \
                     -o Global.model_path=${name} \
                        Global.mean=0.485,0.456,0.406 \
                        Global.std=0.229,0.224,0.225 \
                        PostProcess.box_thresh=0.5 \
                        PostProcess.unclip_ratio=1.5 \
                        Eval.dataset.data_dir=${runtime_dataset_root} \
                        Eval.dataset.label_file_list=${runtime_dataset_root}'/test_icdar2015_label.txt'
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

### 2.8 数据总结

|           Model          | Precision | BatchSize |    prec   |  recall  |  hmean  | framework | FPS  | inputShape |
| ------------------------ | --------- | --------- | --------- | -------- |-------- |---------- | ---  | ---------- |
| ch_PP-OCRv3_det_inferdet | float32   | 1         |   0.4848  | 0.4015   | 0.4392  |   onnx    | ---  |  736x1280  |
| ch_PP-OCRv3_det_inferdet | float16   | 1         |   0.4882  | 0.4092   | 0.4452  |  lyngor   |  15  |  736x1280  |
| ch_PP-OCRv3_det_inferdet | float16   | 1         |   0.4068  | 0.3196   | 0.3580  |  lyngor   |  17  |  960x960   |
| ch_PP-OCRv3_det_inferdet | float16   | 1         |   0.2243  | 0.2128   | 0.2184  |  lyngor   | 1.6  |  2560x1440 |

## 3. 方向分类模型使用流程
### 3.1 下载源代码

源代码同章节 2.1

### 3.2 下载模型

模型下载链接请参考`config`文件夹下`cls config`文件中`model_url`
``` shell
# 请根据model_url下载原始模型
# 推荐将下载到的 ch_ppocr_mobile_v2.0_cls_infer.tar 放在${SAMPLE_ROOT}/weights目录并解压。
# 在weights目录下执行下方指令转为onnx模型

paddle2onnx --model_dir ch_ppocr_mobile_v2.0_cls_infer \
            --model_filename inference.pdmodel \
            --params_filename inference.pdiparams \
            --save_file paddleOCR_cls.onnx \
            --opset_version 10 \
            --input_shape_dict="{'x':[-1,3,-1,-1]}" \
            --enable_onnx_checker True
```

### 3.3 一键运行
按照3.1和3.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、性能测试（对应3.4-3.7章节）

``` bash
bash run.sh -f ./config/user_cls.conf
```

### 3.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# 编译非量化模式
python3 lynxi_model_build.py --model ${model} \
                             --model_type ONNX \
                             --imgsz 48 320 \
                             --mean 127.5 \
                             --variance 127.5 \
                             --input_nodes x
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 3.5 模型比对

``` bash
# ${name}为编译生成物
python3 model_compare.py --model $name \
                         --onnxmodel $onnx_model \
                         --imgsz 48 320 \
                         --mean 127.5 \
                         --variance 127.5
```

### 3.6 数据集精度验证
暂无数据集

### 3.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

### 3.8 数据总结
|           Model          | Precision | BatchSize | framework | FPS  |
| ------------------------ | --------- | --------- | --------- | ---  |
| ch_ppocr_mobile_v2.0_cls | float16   | 1         |  lyngor   | 787  |


## 4. 文本识别模型使用流程
### 4.1 下载源代码

源代码同章节 2.1

### 4.2 下载模型与数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下`rec config`文件中`model_url`和`dataset_url`
``` shell
# 下载目标检测数据集
# 新建文件夹 ${SAMPLE_ROOT}/datasets/rec/test
# 请根据dataset_url链接下载 ch4_test_word_images_gt.zip 并解压至路径 datasets/rec/test
# 请根据dataset_url链接下载 rec_gt_test.txt 至路径 datasets/rec

# 请根据model_url下载原始模型
# 推荐将下载到的 ch_PP-OCRv3_rec_infer.tar 放在${SAMPLE_ROOT}/weights目录并解压。
# 在weights目录下执行下方指令转为onnx模型

paddle2onnx --model_dir ch_PP-OCRv3_rec_infer \
            --model_filename inference.pdmodel \
            --params_filename inference.pdiparams \
            --save_file paddleOCRv3_rec.onnx \
            --opset_version 10 \
            --input_shape_dict="{'x':[-1,3,-1,-1]}" \
            --enable_onnx_checker True
```

### 4.3 一键运行
按照4.1和4.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应4.4-4.7章节）

``` bash
bash run.sh -f ./config/user_rec.conf
```

### 4.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# 编译非量化模式
python3 lynxi_model_build.py --model ${model} \
                             --model_type ONNX \
                             --imgsz 48 320 \
                             --mean 127.5 \
                             --variance 127.5 \
                             --input_nodes x
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 4.5 模型比对

``` bash
# ${name}为编译生成物
python3 model_compare.py --model $name \
                         --onnxmodel $onnx_model \
                         --imgsz 48 320 \
                         --mean 127.5 \
                         --variance 127.5
```
### 4.6 数据集精度验证

``` bash
# 先验证原始模型
# ${runtime_dataset_root}指text_localization数据集目录
# ${name}指待验证lyngor模型
# ${runtime_model_path}指onnx模型
python3 lynxi_val.py -c PaddleOCR/configs/rec/PP-OCRv3/ch_PP-OCRv3_rec.yml \
                     -o Global.model_path=${runtime_model_path} \
                        Global.mean=127.5 \
                        Global.std=127.5 \
                        Global.character_dict_path=PaddleOCR/ppocr/utils/ppocr_keys_v1.txt\
                        Eval.dataset.data_dir=${runtime_dataset_root} \
                        Eval.dataset.label_file_list=${runtime_dataset_root}'/rec_gt_test.txt'

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py -c PaddleOCR/configs/rec/PP-OCRv3/ch_PP-OCRv3_rec.yml \
                     -o Global.model_path=${name} \
                        Global.mean=127.5 \
                        Global.std=127.5 \
                        Global.character_dict_path=PaddleOCR/ppocr/utils/ppocr_keys_v1.txt\
                        Eval.dataset.data_dir=${runtime_dataset_root} \
                        Eval.dataset.label_file_list=${runtime_dataset_root}'/rec_gt_test.txt'
```

### 4.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

### 4.8 数据总结

|      Model      | Precision | BatchSize |    acc    |  norm_edit_dis  | framework | FPS  |
| --------------- | --------- | --------- | --------- | --------------- | --------- | ---  |
| ch_PP-OCRv3_rec | float32   | 1         |   0.6066  |      0.8208     |   onnx    | ---  |
| ch_PP-OCRv3_rec | float16   | 1         |   0.6042  |      0.8206     |  lyngor   | 111  |

## 5. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
