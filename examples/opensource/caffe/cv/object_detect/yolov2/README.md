# Yolov2

### 简介
Yolov2是基于darknet开源训练框架而来的，[官方地址](https://pjreddie.com/darknet/yolo/)：https://pjreddie.com/darknet/yolo/
- ["YOLO9000:Better, Faster, Stronger"](https://arxiv.org/pdf/1612.08242.pdf)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`
本例程使用时需要配合`caffe`框架使用，请自己编译`caffe`并且保证包含`yolov2`需要的层。
另外，本例程中会将后处理部分融合进模型，所以需要添加`Permute`层源码进`caffe`工程进行编译，并且编译`python`接口。

## 2. 使用流程

### 2.1 下载源代码
请根据`config`文件夹下配置文件中`code_url`下载代码到当前目录，请保留代码`git`

``` bash
# 如果代码已经修改后可跳过该步骤
cd darknet2caffe
git checkout f6d9ea33c199dc0881531f75651f2a9abafca73f

# 修改代码
# 查询patch状态
git apply --stat  ../patch/0001-add_postprocess_into_model.patch

# 检查patch是否能正常合入（无提示则正常）
git apply --check ../patch/0001-add_postprocess_into_model.patch

# 打入patch
git am ../patch/0001-add_postprocess_into_model.patch

```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载coco2017val数据集
# 请根据dataset_url链接下载coco2017val.zip到/PROJECT_ROOT/dataset/COCO目录下并解压

# 为了方便使用，创建软连接
# 请保证当前目录在`yolov2`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco datasets/coco

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/COCO/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 推荐将下载到的yolov2.cfg和yolov2.weights放在${SAMPLE_ROOT}/weights目录

# 在后续流程之前需要先把darknet模型转换为caffe模型
cd darknet2caffe
python3 darknet2caffe.py ../weights/yolov2.cfg ../weights/yolov2.weights ../weights/yolov2.prototxt ../weights/yolov2.caffemodel
# 注意：如果报错，"caffe.LayerParameter" has no field named "permute_param"则需要把permute_layer.hpp以及permute_layer.cpp文件加入caffe源码进行编译
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.7章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# 编译非量化模式
python3 lynxi_model_build.py --model ${model_path} \
                             --input_nodes data \
                             --imgsz 608 608    \
                             --mean 0   \
                             --variance 255

# 编译量化模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                             --input_nodes data \
                             --imgsz 608 608    \
                             --mean 0   \
                             --variance 255   \
                             --quant \
                             --quant_images ../../../../../../dataset/COCO/quant_image/
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
python3 lyncompare.py --caffe-model ${caffe_model} \
                      --apu-model ${name}   \
                      --imgsz 608 608
```
### 2.6 coco2017val数据集精度验证

``` bash
# 先验证原始模型，既可以传入darknet模型，也可以传入转换得到的caffe模型
python3 val.py --model ${name} \
               --dataset ${dataset_dir}

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 val.py --model ${name} \
               --dataset ${dataset_dir}
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model         | Precision | BatchSize  | mAP50  | Framework   | FPS  |
| ------------  | --------- | ---------- | ------ | ----------- | ---  |
| yolov2_608    | float32   | 1          | 0.5415 | caffe       |  -   |
| yolov2_416    | float32   | 1          | 0.4759 | caffe       |  -   |
<<<<<<< HEAD
| yolov2_608    | float16   | 1          | 0.5415 | lyngor      |  69  |
| yolov2_608    | int8      | 1          | 0.5309 | lyngor      | 114  |
| yolov2_416    | float16   | 1          | 0.476  | lyngor      |  82  |
| yolov2_416    | int8      | 1          | 0.4662 | lyngor      | 141  |
=======
| yolov2_608    | float16   | 1          | 0.5415 | lyngor      |  80  |
| yolov2_608    | int8      | 1          | 0.5309 | lyngor      | 114  |
| yolov2_416    | float16   | 1          | 0.476  | lyngor      |  91  |
| yolov2_416    | int8      | 1          | 0.4662 | lyngor      | 155  |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
