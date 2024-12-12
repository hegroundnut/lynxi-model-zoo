# Face-Detector-1MB-with-landmark/
本例子用于展示`Face-Detector-1MB-with-landmark/`模型转换示例
[Face-Detector-1MB-with-landmark/](https://github.com/biubug6/Face-Detector-1MB-with-landmark.git)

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
git checkout 2b075657aef954b9426f938ac7fce100b6910fe6
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载widerface人脸数据集
# 请根据dataset_url链接下载WIDER_val.zip到/PROJECT_ROOT/dataset/WiderFace目录下并解压，然后运行下面示例命令，请保证当前路径为/PROJECT_ROOT/dataset/WiderFace
cd WIDER_val/images && find -name "*.jpg" > ../wider_val.txt

# 为了方便使用，创建软连接
# 请保证当前目录在`face_detect_1MB`
mkdir datasets
ln -sf ../../../../../../../dataset/WiderFace/WIDER_val datasets/WIDER_val

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/WiderFace/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/WiderFace/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 模型已经在源代码工程中，使用下述命令建立软连接即可
ln -sf ./Face-Detector-1MB-with-landmark/weights .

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
                             --mean 104 117 123

# 编译量化模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                             --mean 104 117 123   \
                             --quant \
                             --quant_images ../../../../../../dataset/WiderFace/quant_image/
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为pytorch模型
python3 model_compare.py --model ${model} \
                      --torchmodel ${name}   \
                      --mean 104 117 123
```
### 2.6 widerface人脸数据集精度验证

``` bash
# 先验证原始模型
# ${dataset_dir}指widerface数据集目录
# ${name}待验证模型
# ${save_folder_name}人脸检测结果存储目录
python3 test_widerface.py --dataset_folder ${dataset_dir}/images/ \
                        --weights ${name} \
                        --save_folder ${save_folder_name} \
                        --long_side 640
# 利用模型预测结果和真值框计算精度
python3 evaluation.py -p $save_folder_name

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 test_widerface.py --dataset_folder ${dataset_dir}/images/ \
                        --weights ${name} \
                        --save_folder ${save_folder_name} \
                        --long_side 640
# 利用模型预测结果和真值框计算精度
python3 evaluation.py -p $save_folder_name
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model           | Precision | BatchSize  | Input shape    | Easy   | Medium  | Hard   | Framework | FPS  |
| --------------- | --------- | ---------- | ------------   | -----  | ------  | -----  | --------- | ---  |
| mobilenet0.25   | float32   | 1          | [3, 640, 640]  | 0.8721 | 0.8354  | 0.6371 |  pytorch  |  -   |
| RBF_Final       | float32   | 1          | [3, 640, 640]  | 0.8648 | 0.8277  | 0.6217 |  pytorch  |  -   |
| slim_Final      | float32   | 1          | [3, 640, 640]  | 0.8505 | 0.8089  | 0.5951 |  pytorch  |  -   |
| mobilenet0.25   | float16   | 1          | [3, 640, 640]  | 0.8723 | 0.8353  | 0.6368 |   lyngor  |  831 |
| mobilenet0.25   | int8      | 1          | [3, 640, 640]  | 0.8488 | 0.8210  | 0.6289 |   lyngor  |  888 |
| RBF_Final       | float16   | 1          | [3, 640, 640]  | 0.8647 | 0.8278  | 0.6216 |   lyngor  |  672 |
| RBF_Final       | int8      | 1          | [3, 640, 640]  | 0.3406 | 0.4811  | 0.3163 |   lyngor  |  725 |
| slim_Final      | float16   | 1          | [3, 640, 640]  | 0.8498 | 0.8085  | 0.5947 |   lyngor  |  690 |
| slim_Final      | int8      | 1          | [3, 640, 640]  | 0.8331 | 0.7938  | 0.5747 |   lyngor  |  780 |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
