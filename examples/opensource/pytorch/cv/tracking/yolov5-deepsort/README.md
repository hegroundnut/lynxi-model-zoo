# Yolov5-DeepSort
本例子用于展示`Yolov5-DeepSort`模型转换示例
[Yolov5-DeepSort](https://github.com/mikel-brostrom/Yolov5_StrongSORT_OSNet.git)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码
请根据`config`文件夹下配置文件中`code_url`下载代码到当前目录，请保留代码`git`
``` shell
# 首次运行之后，后续都不需要再次运行
# 下载v7.0相关分支代码以及所有的submodules
git clone --branch v7.0 --recurse-submodules  https://github.com/mikel-brostrom/Yolov5_StrongSORT_OSNet.git

cd Yolov5_StrongSORT_OSNet
# 安装python依赖
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

(关于其中使用到的目标检测算法`yolov5`模型编译可以参考`examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5`，本用例仅展示`deepsort`算法中特征提取模型适配过程)
模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载Market-1501数据集以及其属性标注文件
# 请根据model_url链接下载Market-1501-v15.09.15.zip到/PROJECT_ROOT/dataset/Reid目录下并解压
# 进入/PROJECT_ROOT/dataset/Reid
ln -sf Market-1501-v15.09.15 Market-1501
mkdir -p Market-1501/attribute

# 为了方便使用，创建软连接
# 请保证当前目录在`yolov5-deepsort`
mkdir datasets
ln -sf ../../../../../../../dataset/Reid/Market-1501 datasets/Market-1501

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/Reid/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/Reid/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 模型准备
# 请保证当前目录在`yolov5-deepsort`
mkdir weights
ln -sf ./Yolov5_StrongSORT_OSNet/strong_sort/deep/checkpoint/osnet_x0_25_market1501.pth ./weights/osnet_x0_25_market1501.pt
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model}指代2.2中根据model_url下载模型存放位置
# ${batch}可以指定编译模型batch size
# 编译非量化模型
python3 lynxi_model_build.py --model ${model} \
                            --mean 123.68 116.28 103.5 \
                            --variance 58.395 57.12 57.375  \
                            --imgsz 256 128 \
                            --batch_size ${batch}

# 编译量化模型
# lyngor1.11.0量化模型编译失败，暂时不开放该模型量化功能
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
# python3 lynxi_model_build.py --model ${model} \
#                             --mean 123.68 116.28 103.5 \
#                             --variance 58.395 57.12 57.375  \
#                             --imgsz 256 128 \
#                             --batch_size ${batch}   \
#                             --quant \
#                             --quant_images ../../../../../../dataset/Reid/quant_image/   \
#                             --quant_wscale power2

```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# 传入模型以及编译生成物路径
# ${name}为编译生成物路径
# ${torch_model}为pytorch的原始模型
python3 model_compare.py --model $name \
                        --torchmodel $torch_model  \
                        --mean 123.68 116.28 103.5 \
                        --variance 58.395 57.12 57.375
```

### 2.6 Market-1501数据集精度验证

``` bash
# 传入模型或者编译生成物路径，以及数据集路径即可
python3 val_market_1501.py --data $runtime_dataset/Market-1501 \
                        --model ${name}
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model                     | Precision | BatchSize  | map    | Framework  | FPS   |
| ----------------------    | --------- | ---------- | ------ | ---------- | ---   |
| osnet_x0_25_market1501    | float32   | 1          | 0.749  | Pytorch    |  -    |
<<<<<<< HEAD
| osnet_x0_25_market1501    | float16   | 1          | 0.74   | lyngor     |  445  |
=======
| osnet_x0_25_market1501    | float16   | 1          | 0.74   | lyngor     | 992   |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
| osnet_x0_25_market1501    | float16   | 4          | 0.74   | lyngor     | 1478  |
| osnet_x0_25_market1501    | float16   | 8          | 0.74   | lyngor     | 1488  |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
