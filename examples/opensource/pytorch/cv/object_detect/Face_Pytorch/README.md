# Face_Pytorch

### 简介

pytorch框架中的人脸识别算法，包括arcface、cosface、sphereface等:
- [ 原模型2019年后不再维护 ](https://github.com/wujiyang/Face_Pytorch)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

``` bash
# 下载本仓库代码
git clone [本仓库链接]
cd ./lynxi-model-zoo/examples/opensource/pytorch/cv/object_detect/Face_Pytorch/
# 进入源模型代码，再进行后续操作，该部分包含在run.sh中check_code部分。如果想自己手动执行各个流程，请自行手动执行打patch操作。
cd Face_Pytorch
# 切换到该模型提交分支
git checkout 3afd941c01cae3eb73b66a48fa984f41bd6662fc
# 合入patch修改，如果失败，可尝试 git am --abort 后再行合入patch修改
git am ../patch/0001-save-model-pt.patch --ignore-whitespace
```

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

### 2.2 下载模型和数据集

* 1. 模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` bash
# 在当前目录下创建文件夹 weights
cd ./lynxi-model-zoo/examples/opensource/pytorch/cv/object_detect/Face_Pytorch/
mkdir weights
# 获取模型
# 参考代码 ./Face_Pytorch/backbone/cbam.py中289行，save模型 model_ResNet50-IR.pt 
# 保存到目录 ./weights/model_ResNet50-IR.pt
cd Face_Pytorch/backbone
python3 cbam.py
```

``` bash
# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/目录下，建立AgeDB-30/agedb30_align_112目录并放入待量化的图片（简单验证可放入10-20张图片），对应数据集地址：https://pan.baidu.com/s/1sdw1lO5JfP6Ja99O7zprUg
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/AgeDB-30/agedb30_align_112文件夹
# 如果该步骤未进行，则不会编译量化模型
```
* 注意：该模型暂不提供数据集验证流程，仅验证单张输入模型的误差率

### 2.3 一键运行
按照2.1和2.2章节完成模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```
### 2.4 lyngor模型编译

``` bash
# 非量化编译
# model表示待编译的pytorch模型
python3 lynxi_model_build.py --model weights/model_ResNet50-IR.pt
```

``` bash
# 量化编译
# model表示待编译的pytorch模型
python3 lynxi_model_build.py --model weights/model_ResNet50-IR.pt \
                             --quant
```
脚本执行完成之后会输出模型编译是否成功以及生成物保存路径，默认生成物存放在`./runtime`目录。

### 2.4 原始模型与编译生成物输出对比

``` bash
# 编译生成物验证请传入对应模型路径:name 即可（注意需要带'/Net_0/'）
python3 model_compare.py --model $name \
                         --weight $torch_model \
                         --device 0 
```

### 2.5 数据集精度验证
``` bash
# 该模型暂不提供
```

### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 100
```

## 3. 数据总结

|        Model       | Precision | BatchSize  |      MSE    | Framework |   FPS    |
|--------------------|-----------| ---------- |-------------|---------- |----------|
| model_ResNet50-IR          | float16   | 1          |   0.0027     | lyngor   | 116.7295 |
| model_ResNet50-IR          | int8   | 1          |  -----  | lyngor    | 230.0482 |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
