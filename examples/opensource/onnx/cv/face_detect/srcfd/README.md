# scrfd
本例子用于展示`scrfd`模型转换示例。
[仓库链接](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

请根据`config`文件夹下配置文件中`code_url`下载代码到当前目录，请保留代码`git`

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载widerface人脸数据集
# 请根据dataset_url链接下载WIDER_val.zip到/PROJECT_ROOT/dataset/WiderFace目录下并解压，然后运行下面示例命令，请保证当前路径为/PROJECT_ROOT/dataset/WiderFace
cd WIDER_val/images && find -name "*.jpg" > ../wider_val.txt

# 为了方便使用，创建软连接
# 请保证当前目录在`scrfd`
mkdir datasets
ln -s ../../../../../../../dataset/WiderFace/WIDER_val datasets/WIDER_val

# 请根据model_url下载原始模型, 本示例使用SCRFD_500M, 如果已经是onnx模型请忽略下面的步骤
# 请根据code_url克隆源码, 切换分支 git checkout 8822b11052edac083bec09249f2f779f2061c10f 
# 目录切换至detection/scrfd下，放置一张图片xxx.jpg, 将下载到的 model.pth 放在当前目录的weights目录下, 转换成onnx模型
python tools/scrfd2onnx.py configs/scrfd/scrfd_500m.py \
                           weights/model.pth \
                           --shape 640 640 \
                           --input-img xxx.jpg \
                           --output-file weights/scrfd.onnx
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据onnx模型存放位置
# 编译非量化模式
python3 lynxi_model_build.py --model ${model_path} \
                             --imgsz 640 640 \
                             --mean 127.5 \
                             --variance 128.0

# 非量化模式下编译的模型与原始模型的精度相差很大，因此暂未对量化模式编译的模型进行测试，解决了float16的精度问题后再提供相关测试数据。
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为onnx模型
python3 lyncompare.py --lynxi_model ${model} \
                      --onnx_model ${name} \
                      --imgsz 640 640 \
                      --mean 127.5 \
                      --variance 128.0
```

### 2.6 widerface人脸数据集精度验证

``` bash
# 先验证原始模型
# ${runtime_dataset_root}指widerface数据集目录
# ${name}待验证模型
# ${resuls_folde}人脸检测结果存储目录
python3 lynxi_val.py --model_path ${name} \
                     --imgsz 640 640 \
                     --mean 127.5 \
                     --variance 128.0 \
                     --dataset_folder ${runtime_dataset_root} \
                     --save_folder ${resuls_folde}
# 利用模型预测结果和真值框计算精度。
python ./evaluation.py -p $SAMPLE_ROOT/${resuls_folde} \
                       -g ./ground_truth

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py --model_path ${name} \
                     --imgsz 640 640 \
                     --mean 127.5 \
                     --variance 128.0 \
                     --dataset_folder ${runtime_dataset_root} \
                     --save_folder ${resuls_folde}
# 利用模型预测结果和真值框计算精度
python ./evaluation.py -p $SAMPLE_ROOT/${resuls_folde} \
                       -g ./ground_truth
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model           | Backbone           | Precision | BatchSize  | AP_easy | AP_medium | AP_hard | Framework | FPS  |               other            |
| --------------- | --------- | --------- | ---------- | ------  | --------- | ------- | --------- | ---  | ------------------------------ |
| SCRFD_500M      | Depth-wise Conv   | float32   | 1          | 90.57 | 88.12 | 68.51 | Pytorch | ---  | 官方数据 |
| SCRFD_500M      | Depth-wise Conv   | float32   | 1          | 90.39 | 87.98 | 67.71 | Onnx    | 20   | 640 * 640 测试 |
| SCRFD_500M      | Depth-wise Conv   | float16   | 1          | 88.10 | 83.81 | 61.62 | Lyngor  | 104  | 640 * 640 测试 |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
