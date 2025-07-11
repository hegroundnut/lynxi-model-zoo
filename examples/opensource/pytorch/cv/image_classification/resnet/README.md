# Pytorch resnet

### 简介

这是来自torchvision实现ResNet-18，ResNet-34，ResNet-50，ResNet-101，ResNet-152。详情请阅读以下论文：
- [Deep Residual Learning for Image Recognition](http://arxiv.org/abs/1512.03385)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

``` bash
# 下载本仓库代码
git clone [本仓库链接]
cd ./lynxi-model-zoo/examples/opensource/pytorch/cv/image_classification/resnet/
```

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

### 2.2 下载模型和数据集

* 1. 模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` bash
# 下载模型
# 将下载的模型权重放到./weights/路径下，并进行重命名：
mv resnet18-f37072fd.pth resnet18.pth
mv resnet34-b627a593.pth resnet34.pth
mv resnet50-0676ba61.pth resnet50.pth
mv resnet101-63fe2227.pth resnet101.pth
mv resnet152-394f9c45.pth resnet152.pth
```

``` bash
# 下载ILSVRC2012_val数据集
# 请根据dataset_url链接下载ILSVRC2012_val.zip到/PROJECT_ROOT/dataset/ilsvrc2012目录下并解压

# 创建数据软连接
# 请保证当前路径在resnet目录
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
# arch表示网络结构名称，这里可以是{resnet18, resnet34, resnet50, resnet101, resnet152}
python3 lynxi_model_build.py --model ${model} \
                                --arch ${arch} \
                                --mean 123.675 116.28 103.53 \
                                --variance 58.395 57.12 57.375
```

``` bash
# 量化编译
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
# model表示待编译的pytorch模型
# arch表示网络结构名称，这里可以是{resnet18, resnet34, resnet50, resnet101, resnet152}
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

| Model        | Precision | BatchSize  | TOP1     | TOP5     | Framework | FPS  |
| ------------ | --------- | ---------- | -------- | -------- | --------- | ---  |
| resnet18     | float32   | 1          | 0.68932  | 0.88764  | Pytorch   |  -   |
| resnet34     | float32   | 1          | 0.72782  | 0.91118  | Pytorch   |  -   |
| resnet50     | float32   | 1          | 0.75358  | 0.92516  | Pytorch   |  -   |
| resnet101    | float32   | 1          | 0.76842  | 0.93436  | Pytorch   |  -   |
| resnet152    | float32   | 1          | 0.77858  | 0.93834  | Pytorch   |  -   |
| resnet18     | float16   | 1          | 0.68942  | 0.88756  | lyngor    | 542  |
| resnet18     | float16   | 4          | 0.68948  | 0.8875   | lyngor    | 1401 |
| resnet18     | float16   | 8          | 0.68948  | 0.8875   | lyngor    | 1936 |
| resnet18     | float16   | 16         | 0.68948  | 0.8875   | lyngor    | 2055  |
| resnet18     | int8      | 1          | 0.68748  | 0.88616  | lyngor    | 1665 |
| resnet18     | int8      | 4          | 0.68674  | 0.88536  | lyngor    | 2359 |
| resnet18     | int8      | 8          | 0.68834  | 0.8869   | lyngor    | 3017 |
| resnet18     | int8      | 16         | 0.68904  | 0.8859   | lyngor    | 3270 |
| resnet34     | float16   | 1          | 0.72804  | 0.91112  | lyngor    | 308  |
| resnet34     | float16   | 4          | 0.72786  | 0.91116  | lyngor    | 750  |
| resnet34     | float16   | 8          | 0.72786  | 0.91116  | lyngor    | 1064 |
| resnet34     | float16   | 16         | 0.72786  | 0.91116  | lyngor    | 1147 |
| resnet34     | int8      | 1          | 0.72732  | 0.91114  | lyngor    | 629  |
| resnet34     | int8      | 4          | 0.72708  | 0.9106   | lyngor    | 1390 |
| resnet34     | int8      | 8          | 0.72652  | 0.9106   | lyngor    | 1792 |
| resnet34     | int8      | 16         | 0.72708  | 0.9104   | lyngor    | 1953 |
| resnet50     | float16   | 1          | 0.7537   | 0.92524  | lyngor    | 252  |
| resnet50     | float16   | 4          | 0.75364  | 0.92524  | lyngor    | 645  |
| resnet50     | float16   | 8          | 0.75364  | 0.92524  | lyngor    | 899  |
| resnet50     | float16   | 16         | 0.75358  | 0.92524  | lyngor    | 916  |
| resnet50     | int8      | 1          | 0.75186  | 0.9245   | lyngor    | 518  |
| resnet50     | int8      | 4          | 0.75168  | 0.9243   | lyngor    | 1074 |
| resnet50     | int8      | 8          | 0.75142  | 0.92454  | lyngor    | 1319 |
| resnet50     | int8      | 16         | 0.75238  | 0.9246   | lyngor    | 1338 |
| resnet101    | float16   | 1          | 0.76832  | 0.93436  | lyngor    | 144  |
| resnet101    | float16   | 4          | 0.76834  | 0.93438  | lyngor    | 389  |
| resnet101    | float16   | 8          | 0.76834  | 0.93438  | lyngor    | 534  |
| resnet101    | float16   | 16         | 0.76844  | 0.9344   | lyngor    | 529  |
| resnet101    | int8      | 1          | 0.76844  | 0.9341   | lyngor    | 236  |
| resnet101    | int8      | 4          | 0.76642  | 0.9332   | lyngor    | 618  |
| resnet101    | int8      | 8          | 0.76766  | 0.93348  | lyngor    | 808  |
| resnet101    | int8      | 16         | 0.76736  | 0.93366  | lyngor    | 796  |
| resnet152    | float16   | 1          | 0.77854  | 0.93838  | lyngor    | 106  |
| resnet152    | float16   | 4          | 0.7785   | 0.93834  | lyngor    | 288  |
| resnet152    | float16   | 8          | 0.7785   | 0.93834  | lyngor    | 371  |
| resnet152    | float16   | 16         | 0.77842  | 0.93832  | lyngor    | 360  |
| resnet152    | int8      | 1          | 0.77764  | 0.9378   | lyngor    | 163  |
| resnet152    | int8      | 4          | 0.7762   | 0.93782  | lyngor    | 460  |
| resnet152    | int8      | 8          | 0.77672  | 0.93828  | lyngor    | 564  |
| resnet152    | int8      | 16         | 0.77696  | 0.93786  | lyngor    | 540  |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
