# ONNX-YOLOv4
本例子用于展示`ONNX-YOLOv4`模型转换示例(模型会从darknet转到pytorch再导出onnx)
[Pytorch-YOLOv4](https://github.com/WongKinYiu/PyTorch_YOLOv4.git)
原始版本[YOLOv4](https://github.com/AlexeyAB/darknet.git)为`darknet`版本

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

请根据`config`文件夹下配置文件中`code_url`下载代码到当前目录，请保留代码`git`

``` shell
# 请先进入代码目录之后再进行后续操作
# 该部分内容包含在run.sh中的check_code部分，如果想自己手动分步执行各个流程，请先手动执行打patch操作！！！
# 首次执行之后，后面可跳过本步骤
# 切换到patch指定提交
git checkout eb5f1663ed0743660b8aa749a43f35f505baa325
# 合入patch修改
git am ../patch/0001_fix_yolov4_build.patch --ignore-whitespace
# 如果运行失败请查看错误log，咨询相关开发人员
# 安装相关依赖
# 如果已安装pytroch，可以不必使用requirements中限定的pytroch版本
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载coco2017val数据集
# 请根据dataset_url链接下载coco2017val.zip到/PROJECT_ROOT/dataset/COCO目录下并解压

# 为了方便使用，创建软连接
# 请保证当前目录在`YOLOv4`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco datasets/coco
** 注意：如果使用了其它工程带有的coco2017val数据集，需要先删除val2017.cache
rm ./datasets/coco/val2017.cache

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/COCO/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 代码内部会先把darknet的权重转为onnx
# 推荐将下载到的模型放在${SAMPLE_ROOT}/weights目录
# 目前支持的模型列表如下：
[yolov4 yolov4-csp yolov4-tiny yolov4-csp-swish yolov4-csp-x-swish]
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.7章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# ${input_shape}用于设置模型输入尺寸
# ${model_name}用来区分同一模型，不同输入
# 编译非量化非x7模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name} \
                                --post_mode 0

# 编译非量化x7模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name} \
                                --post_mode 1

# 编译量化非x7模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name} \
                                --quant \
                                --quant_images ../../../../../../dataset/COCO/quant_image/ \
                                --post_mode 0

# 编译量化x7模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name} \
                                --quant \
                                --quant_images ../../../../../../dataset/COCO/quant_image/ \
                                --post_mode 1
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为pytorch模型
# ${input_shape}用于设置模型输入尺寸
python3 model_compare.py --model ${model} \
                      --weight ${name}   \
                      --imgsz $input_shape $input_shape   \
                      --variance 255
```
### 2.6 coco2017val数据集精度验证

``` bash
# 先验证原始模型
# 比如这里${name}指代 yolov4.weights(代码中会转为onnx模型)
python3 evaluation.py --data ./PyTorch_YOLOv4/data/coco.yaml \
                --weight ${name} \
                --img-size $input_shape    \
                --device 0  \
                --cfg ./PyTorch_YOLOv4/cfg/yolov4.cfg   \
                --batch-size 1

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 evaluation.py --data ./PyTorch_YOLOv4/data/coco.yaml \
                --weight ${name} \
                --img-size $input_shape    \
                --device 0  \
                --cfg ./PyTorch_YOLOv4/cfg/yolov4.cfg   \
                --batch-size 1
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 100
```

## 3. 数据总结

(注： 其中x7模式精度低一些原因主要在于x7模式在nms阶段不能设置multi_label，其余测试和原始工程一致，multi_label=True)
| Model                                           | Precision | BatchSize  | map50 | Framework | FPS |
| ----------------------------------------------- | --------- | ---------- | ----  | --------- | --  |
| yolov4-320                                      | float32   | 1          | 0.494 | ONNX      |  -  |
| yolov4-416                                      | float32   | 1          | 0.571 | ONNX      |  -  |
| yolov4-512                                      | float32   | 1          | 0.617 | ONNX      |  -  |
| yolov4-608                                      | float32   | 1          | 0.640 | ONNX      |  -  |
| yolov4-640                                      | float32   | 1          | 0.649 | ONNX      |  -  |
| yolov4-tiny                                     | float32   | 1          | 0.345 | ONNX      |  -  |
| yolov4-csp                                      | float32   | 1          | 0.674 | ONNX      |  -  |
| yolov4-csp-swish                                | float32   | 1          | 0.686 | ONNX      |  -  |
| yolov4-csp-x-swish                              | float32   | 1          | 0.699 | ONNX      |  -  |
| yolov4-320_onnx_b1_h320_w320                    | float16   | 1          | 0.492 | lyngor    |  44 |
| yolov4-320_onnx_b1_h320_w320_quant              | int8      | 1          | 0.528 | lyngor    |  61 |
| yolov4-320_onnx_b1_h320_w320_x7                 | float16   | 1          | 0.486 | lyngor    |  40 |
| yolov4-320_onnx_b1_h320_w320_x7_quant           | int8      | 1          | 0.519 | lyngor    |  54 |
| yolov4-416_onnx_b1_h416_w416                    | float16   | 1          | 0.571 | lyngor    |  17 |
| yolov4-416_onnx_b1_h416_w416_quant              | int8      | 1          | 0.601 | lyngor    |  21 |
| yolov4-416_onnx_b1_h416_w416_x7                 | float16   | 1          | 0.565 | lyngor    |  17 |
| yolov4-416_onnx_b1_h416_w416_x7_quant           | int8      | 1          | 0.593 | lyngor    |  21 |
| yolov4-512_onnx_b1_h512_w512                    | float16   | 1          | 0.618 | lyngor    |  7  |
| yolov4-512_onnx_b1_h512_w512_quant              | int8      | 1          | 0.642 | lyngor    |  8  |
| yolov4-512_onnx_b1_h512_w512_x7                 | float16   | 1          | 0.612 | lyngor    |  7  |
| yolov4-512_onnx_b1_h512_w512_x7_quant           | int8      | 1          | 0.636 | lyngor    |  9  |
| yolov4-608_onnx_b1_h608_w608                    | float16   | 1          | 0.640 | lyngor    |  7  |
| yolov4-608_onnx_b1_h608_w608_quant              | int8      | 1          | 0.668 | lyngor    |  9  |
| yolov4-608_onnx_b1_h608_w608_x7                 | float16   | 1          | 0.636 | lyngor    |  7  |
| yolov4-608_onnx_b1_h608_w608_x7_quant           | int8      | 1          | 0.663 | lyngor    |  9  |
| yolov4-640_onnx_b1_h640_w640                    | float16   | 1          | 0.649 | lyngor    |  6  |
| yolov4-640_onnx_b1_h640_w640_quant              | int8      | 1          | 0.679 | lyngor    |  8  |
| yolov4-640_onnx_b1_h640_w640_x7                 | float16   | 1          | 0.644 | lyngor    |  6  |
| yolov4-640_onnx_b1_h640_w640_x7_quant           | int8      | 1          | 0.673 | lyngor    |  8  |
| yolov4-tiny_onnx_b1_h416_w416                   | float16   | 1          | 0.345 | lyngor    | 355 |
| yolov4-tiny_onnx_b1_h416_w416_quant             | int8      | 1          | 0.336 | lyngor    | 457 |
| yolov4-tiny_onnx_b1_h416_w416_x7                | float16   | 1          | 0.338 | lyngor    | 365 |
| yolov4-tiny_onnx_b1_h416_w416_x7_quant          | int8      | 1          | 0.331 | lyngor    | 472 |
| yolov4-csp_onnx_b1_h640_w640                    | float16   | 1          | 0.686 | lyngor    |  14 |
| yolov4-csp_onnx_b1_h640_w640_quant              | int8      | 1          | 0.669 | lyngor    |  19 |
| yolov4-csp_onnx_b1_h640_w640_x7                 | float16   | 1          | 0.679 | lyngor    |  16 |
| yolov4-csp_onnx_b1_h640_w640_x7_quant           | int8      | 1          | 0.663 | lyngor    |  22 |
| yolov4-csp-swish_onnx_b1_h640_w640              | float16   | 1          | 0.674 | lyngor    |  7  |
| yolov4-csp-swish_onnx_b1_h640_w640_quant        | int8      | 1          | 0.641 | lyngor    |  9  |
| yolov4-csp-swish_onnx_b1_h640_w640_x7           | float16   | 1          | 0.668 | lyngor    |  7  |
| yolov4-csp-swish_onnx_b1_h640_w640_x7_quant     | int8      | 1          | 0.640 | lyngor    |  9  |
| yolov4-csp-x-swish_onnx_b1_h640_w640            | float16   | 1          | 0.699 | lyngor    |  8  |
| yolov4-csp-x-swish_onnx_b1_h640_w640_quant      | int8      | 1          | 0.685 | lyngor    |  11 |
| yolov4-csp-x-swish_onnx_b1_h640_w640_x7         | float16   | 1          | 0.692 | lyngor    |  9  |
| yolov4-csp-x-swish_onnx_b1_h640_w640_x7_quant   | int8      | 1          | 0.680 | lyngor    |  12 |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
