# Face-attribute
本例子用于展示`insightface`人脸性别年龄模型转换示例
[insightface](https://github.com/deepinsight/insightface.git)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 暂无开源数据集可供使用

# 请根据model_url下载原始模型
# 目前提供链接下载到的是insightface提供的人脸相关模型包，buffalo_s.zip
# 该压缩包内包含人脸检测、关键点检测、人脸年龄性别、人脸特征提取四个模型，当前工程仅使用人脸年龄性别模型
# 解压该压缩包，将其中的genderage.onnx放置在./weights/目录下
```

### 2.2 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.3-2.5章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.3 lyngor模型编译

``` bash
# ${model}指代2.2中根据model_url下载模型存放位置
# 编译非量化模型
python3 lynxi_model_build.py --model ${model} \
                                --input_nodes data \
                                --imgsz 96 96

# 无数据集，所以不展示量化

```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# 传入模型以及编译生成物路径
python3 lyncompare.py --onnx-model ${onnx_model} \
                      --apu-model ${name}
```

### 2.5 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerf $name 10000
```

## 3. 数据总结

| Model        | Precision | BatchSize  | mse_loos | Framework  | FPS  |
| ---------    | --------- | ---------- | -------- | ---------- | ---  |
| genderage    | float32   | 1          | -        | Pytorch    |  -   |
<<<<<<< HEAD
| genderage    | float16   | 1          | 4.75e-9  | lyngor     | 4871 |
=======
| genderage    | float16   | 1          | 4.75e-9  | lyngor     | 5241 |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
| genderage    | int8      | 1          | -        | lyngor     | -    |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
