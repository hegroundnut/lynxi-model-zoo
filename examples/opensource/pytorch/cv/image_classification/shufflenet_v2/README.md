# Pytorch ShuffleNet V2

### 简介

这是来自torchvision实现shufflenetv2-0.5以及shufflenetv2-1.0。详情请阅读以下论文：
- [ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design](https://arxiv.org/abs/1807.11164)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

``` bash
# 下载本仓库代码
git clone [本仓库链接]
cd ./lynxi-model-zoo/examples/opensource/pytorch/cv/image_classification/shufflenet_v2/
```

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

### 2.2 下载模型和数据集

* 1. 模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` bash
# 下载模型
# 将下载的模型权重放到./weights/路径下，并进行重命名：
mv shufflenetv2_x0.5-f707e7126e.pth shufflenetv2_x0.5.pth
mv shufflenetv2_x1-5666bf0f80.pth shufflenetv2_x1.pth
```

``` bash
# 下载ILSVRC2012_val数据集
# 请根据dataset_url链接下载ILSVRC2012_val.zip到/PROJECT_ROOT/dataset/ilsvrc2012目录下并解压

# 创建数据软连接
# 请保证当前路径在shufflenet_v2目录
mkdir ./datasets/
ln -sf ../../../../../../../dataset/ilsvrc2012/ ./datasets/

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/ilsvrc2012/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/ilsvrc2012/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型
```

*注意：如果数据集下载失败则不会进行模型精度验证！
### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```
### 2.4 lyngor模型编译

``` bash
# 非量化编译
# model表示待编译的pytorch模型
# arch表示网络结构名称，这里可以是{shufflenetv2_x0.5, shufflenetv2_x1}
python3 lynxi_model_build.py --model ${model} \
                                --arch ${arch} \
                                --mean 123.675 116.28 103.53 \
                                --variance 58.395 57.12 57.375
```

``` bash
# 量化编译
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
# model表示待编译的pytorch模型
# arch表示网络结构名称，这里可以是{shufflenetv2_x0.5, shufflenetv2_x1}
python3 lynxi_model_build.py --model ${model} \
                                --arch ${arch} \
                                --mean 123.675 116.28 103.53 \
                                --variance 58.395 57.12 57.375
                                --quant \
                                --quant_images ../../../../../../dataset/ilsvrc2012/quant_image/
```
脚本执行完成之后会输出模型编译是否成功以及生成物保存路径，默认生成物存放在`./runtime`目录。

### 2.4 原始模型与编译生成物输出对比

``` bash
# 编译生成物验证请传入对应模型路径:name 即可（注意需要带'/Net_0/'）
# 注意这里传入的模型是前面2.3中生成的torch.jit.trace保存的模型
python3 model_compare.py --model $name \
                        --weight $torch_model  \
                        --device 0 \
                        --mean 123.675 116.28 103.53 \
                        --variance 58.395 57.12 57.375
```

### 2.5 ILSVRC2012数据集精度验证
``` bash
# 编译生成物验证请传入对应模型路径:name即可（注意需要带'/Net_0/'）
# 注意这里传入的pytorch模型是前面2.3中生成的torch.jit.trace保存的模型
python3 val.py --model ${name} \
                --mean 123.675 116.28 103.53 \
                --variance 58.395 57.12 57.375    \
                --dataset_root ${dataset_dir}
```

### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model                                  | Precision | BatchSize  | TOP1     | TOP5     | Framework | FPS  |
| -------------------------------------- | --------- | ---------- | -------- | -------- | --------- | ---  |
| shufflenetv2_x0.5                      | float32   | 1          | 0.60552  | 0.81746  | Pytorch   |  -   |
| shufflenetv2_x1                        | float32   | 1          | 0.69362  | 0.88316  | Pytorch   |  -   |
<<<<<<< HEAD
| shufflenetv2_x0.5_b1_h224_w224         | float16   | 1          | 0.60552  | 0.81752  | lyngor    | 855  |
| shufflenetv2_x0.5_b1_h224_w224_quant   | int8      | 1          | 0.54886  | 0.77256  | lyngor    | 855  |
| shufflenetv2_x1_b1_h224_w224           | float16   | 1          | 0.6938   | 0.88342  | lyngor    | 462  |
| shufflenetv2_x1_b1_h224_w224_quant     | int8      | 1          | 0.61278  | 0.8322   | lyngor    | 441  |
=======
| shufflenetv2_x0.5_b1_h224_w224         | float16   | 1          | 0.60552  | 0.81752  | lyngor    | 954  |
| shufflenetv2_x0.5_b1_h224_w224_quant   | int8      | 1          | 0.54886  | 0.77256  | lyngor    | 868  |
| shufflenetv2_x1_b1_h224_w224           | float16   | 1          | 0.6938   | 0.88342  | lyngor    | 510  |
| shufflenetv2_x1_b1_h224_w224_quant     | int8      | 1          | 0.61278  | 0.8322   | lyngor    | 510  |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
