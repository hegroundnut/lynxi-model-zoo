# Pytorch Deit

### 简介

这是来自facebook实现Deit。详情请阅读以下论文：
- [DeiT: Data-efficient Image Transformers](https://arxiv.org/abs/2012.12877)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

``` bash
# 下载本仓库代码
git clone [本仓库链接]
cd ./lynxi-model-zoo/examples/opensource/pytorch/cv/image_classification/Deit/
```

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

### 2.2 下载模型和数据集

* 1. 模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` bash
# 下载模型
# 将下载的模型权重放到./weights/路径下，并进行重命名：
mv deit_tiny_patch16_224-a1311bcf.pth deit_tiny_patch16_224.pth
mv deit_small_patch16_224-cd65a155.pth deit_small_patch16_224.pth
mv deit_base_patch16_224-b5f2ef4d.pth deit_base_patch16_224.pth
mv deit_tiny_distilled_patch16_224-b40b3cf7.pth deit_tiny_distilled_patch16_224.pth
mv deit_small_distilled_patch16_224-649709d9.pth deit_small_distilled_patch16_224.pth
mv deit_base_distilled_patch16_224-df68dfff.pth deit_base_distilled_patch16_224.pth
```

``` bash
# 下载ILSVRC2012_val数据集
# 请根据dataset_url链接下载ILSVRC2012_val.zip到/PROJECT_ROOT/dataset/ilsvrc2012目录下并解压

# 创建数据软连接
# 请保证当前路径在Deit目录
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
# arch表示网络结构名称，这里可以是deit_base_patch16_224
python3 lynxi_model_build.py --model ${model} \
                                --arch ${arch} \
                                --mean 123.675 116.28 103.53 \
                                --variance 58.395 57.12 57.375
```

脚本执行完成之后会输出模型编译是否成功以及生成物保存路径，默认生成物存放在`./runtime`目录。

### 2.4 原始模型与编译生成物输出对比

``` bash
# 编译生成物验证请传入对应模型路径:name 即可（注意需要带'/Net_0/'）
python3 model_compare.py --model $name \
                        --weight $torch_model  \
                        --device 0 \
                        --mean 123.675 116.28 103.53 \
                        --variance 58.395 57.12 57.375
```

### 2.5 ILSVRC2012数据集精度验证
``` bash
# 编译生成物验证请传入对应模型路径:name即可（注意需要带'/Net_0/'）
python3 val.py --model ${name} \
                --mean 123.675 116.28 103.53 \
                --variance 58.395 57.12 57.375    \
                --dataset_root ${dataset_dir}
```

### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 100
```

## 3. 数据总结

| Model                                     | Precision | BatchSize  | TOP1     | TOP5     | Framework | FPS  |
| ----------------------------------------- | --------- | ---------- | -------- | -------- | --------- | ---  |
| deit_tiny_patch16_224                     | float32   | 1          | 0.72026  | 0.91086  | Pytorch   |  -   |
| deit_small_patch16_224                    | float32   | 1          | 0.79716  | 0.9497   | Pytorch   |  -   |
| deit_base_patch16_224                     | float32   | 1          | 0.81742  | 0.95578  | Pytorch   |  -   |
| deit_tiny_distilled_patch16_224           | float32   | 1          | 0.7441   | 0.91844  | Pytorch   |  -   |
| deit_small_distilled_patch16_224          | float32   | 1          | 0.81042  | 0.95328  | Pytorch   |  -   |
| deit_base_distilled_patch16_224           | float32   | 1          | 0.83248  | 0.96448  | Pytorch   |  -   |
| deit_tiny_patch16_224                     | float16   | 1          | 0.71992  | 0.91066  | lyngor    |  99  |
| deit_small_patch16_224                    | float16   | 1          | 0.79712  | 0.94956  | lyngor    |  58  |
| deit_base_patch16_224                     | float16   | 1          | 0.81734  | 0.95568  | lyngor    |  25  |
<<<<<<< HEAD
| deit_tiny_distilled_patch16_224           | float16   | 1          | 0.74416  | 0.91878  | lyngor    |  98  |
=======
| deit_tiny_distilled_patch16_224           | float16   | 1          | 0.74416  | 0.91878  | lyngor    | 115  |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
| deit_small_distilled_patch16_224          | float16   | 1          | 0.8104   | 0.95312  | lyngor    |  57  |
| deit_base_distilled_patch16_224           | float16   | 1          | 0.83208  | 0.9645   | lyngor    |  25  |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
