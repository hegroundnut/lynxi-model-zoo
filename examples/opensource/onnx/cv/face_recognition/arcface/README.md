# Face-recognition
本例子用于展示`insightface`人脸特征提取模型转换示例
[insightface](https://github.com/deepinsight/insightface.git)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载数据集
# 根据dataset_url下载数据集压缩包，提取其中的[agedb_30.bin cfp_ff.bin cfp_fp.bin lfw.bin]四个文件到./datasets/face_recognition目录

# 如果需要查看模型量化之后精度和性能，请自行在./datasets/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于./datasets/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 目前提供链接下载到的是insightface提供的人脸相关模型包，buffalo_s.zip
# 该压缩包内包含人脸检测、关键点检测、人脸年龄性别、人脸特征提取四个模型，当前工程仅使用人脸年龄性别模型
# 解压该压缩包，将其中的w600k_mbf.onnx放置在./weights/目录下
```

### 2.2 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.3 lyngor模型编译

``` bash
# ${model}指代2.2中根据model_url下载模型存放位置
# 编译非量化模型
python3 lynxi_model_build.py --model ${model} \
                             --input_nodes input.1 \
                             --imgsz 112 112    \
                             --mean 127.5   \
                             --variance 127.5

# 编译量化模型
# 使用目标检测图片进行量化编译过程演示（不保证精度）
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model} \
                             --input_nodes input.1  \
                             --imgsz 112 112    \
                             --mean 127.5   \
                             --variance 127.5   \
                             --quant \
                             --quant_images ./datasets/quant_images/'
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# 传入模型以及编译生成物路径
python3 lyncompare.py --onnx-model ${onnx_model} \
                      --apu-model ${name}   \
                      --imgsz 112 112   \
                      --mean 127.5 \
                      --variance 127.5
```

### 2.5 精度比对

``` bash
# ${name}代表待验证模型路径，既可以是onnx文件也可以是lyngor编译生成物
# ${dataset_dir}代表数据集路径，默认为./datasets/face_recognition
python3 verification.py --weights ${name} \
                        --bin-path ${dataset_dir}
```
### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model        | Precision | BatchSize  | lfw      | cfp-ff  | cfp-fp  | agedb_30 | Framework  | FPS  |
| ---------    | --------- | ---------- | -------- | ------- | ------- | -------- | ---------- | ---  |
| w600k_mbf    | float32   | 1          |  0.99617 | 0.99614 | 0.95943 |  0.96483 | ONNX       |  -   |
| w600k_mbf    | float16   | 1          |  0.99617 | 0.99614 | 0.96014 |  0.96450 | lyngor     |  667 |
<<<<<<< HEAD
| w600k_mbf    | int8      | 1          |  0.99517 | 0.99371 | 0.95943 |  0.93700 | lyngor     |  669 |
=======
| w600k_mbf    | int8      | 1          |  0.99517 | 0.99371 | 0.95943 |  0.93700 | lyngor     |  702 |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
