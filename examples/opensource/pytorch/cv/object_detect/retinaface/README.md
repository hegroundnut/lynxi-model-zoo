# Retinaface
本例子用于展示`Retinaface`模型转换示例。
[仓库链接](https://github.com/biubug6/Pytorch_Retinaface.git)
[论文链接](https://arxiv.org/pdf/1905.00641.pdf)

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
# 切换到指定版本
git checkout b984b4b775b2c4dced95c1eadd195a5c7d32a60b 
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载widerface人脸数据集
# 请根据dataset_url链接下载WIDER_val.zip到/PROJECT_ROOT/dataset/WiderFace目录下并解压，然后运行下面示例命令，请保证当前路径为/PROJECT_ROOT/dataset/WiderFace
cd WIDER_val/images && find -name "*.jpg" > ../wider_val.txt

# 为了方便使用，创建软连接
# 请保证当前目录在`Pytorch_Retinaface`
mkdir datasets
ln -s ../../../../../../../dataset/WiderFace/WIDER_val datasets/WIDER_val

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/WiderFace/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/WiderFace/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 推荐将下载到的 Resnet50_Final.pth 重命名为 retinaface_resnet50.pth， 放在${SAMPLE_ROOT}/weights目录

```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# 编译非量化模式
python3 lynxi_model_build.py --model ${model} \
                             --mean 104 117 123 \

# 编译量化模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                             --mean 104 117 123 \
                             --quant \
                             --quant_images ../../../../../../dataset/WiderFace/quant_image/
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为pytorch模型
python3 lyncompare.py --model ${model} \
                      --torchmodel ${name} \
                      --mean 104 117 123 \
```
### 2.6 widerface人脸数据集精度验证

``` bash
# 先验证原始模型
# ${runtime_dataset_root}指widerface数据集目录
# ${name}待验证模型
# ${resuls_folde}人脸检测结果存储目录
python3 lynxi_val.py --dataset_folder ${runtime_dataset_root} \
                     --model_path ${name} \
                     --mean 104 117 123 \
                     --save_folder ${resuls_folde}
# 利用模型预测结果和真值框计算精度。
python ./evaluation.py -p $SAMPLE_ROOT/${resuls_folde} \
                       -g ./ground_truth

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py --dataset_folder ${runtime_dataset_root} \
                     --model_path ${name} \
                     --mean 104 117 123 \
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

| Model           | Precision | BatchSize  | AP_easy | AP_medium | AP_hard | Framework | FPS  |               other            |
| --------------- | --------- | ---------- | ------  | --------- | ------- | --------- | ---  | ------------------------------ |
| Retinaface      | float32   | 1          | 96.942  |   96.175  |  91.857 | Pytorch   | ---  | 官方结果(翻转和多尺度测试)       |
| Retinaface      | float32   | 1          | 92.264  |   91.556  |  83.393 | Pytorch   | 50   | 单尺度(1200 * 800) w * h测试    |
<<<<<<< HEAD
| Retinaface      | float16   | 1          | 92.258  |   91.558  |  83.417 | lyngor    | 3    | 单尺度(1200 * 800) w * h测试    |
=======
| Retinaface      | float16   | 1          | 92.258  |   91.558  |  83.417 | lyngor    | 5    | 单尺度(1200 * 800) w * h测试    |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
