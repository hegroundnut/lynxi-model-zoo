# YOLOX
本例子用于展示`YOLOX`模型转换示例
原始工程链接[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX.git)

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
git checkout ac58e0a5e68e57454b7b9ac822aced493b553c53
# 合入patch修改
git am ../patch/0001-yolox_lynxi_patch.patch --ignore-whitespace
# 如果运行失败请查看错误log，咨询相关开发人员
# 安装相关依赖
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载COCO的val2017数据集
# 请根据dataset_url链接下载val2017.zip和annotations_trainval2017.zip到/PROJECT_ROOT/dataset/COCO目录下并解压

# 为了方便使用，创建软连接
# 请保证当前目录在`Megvii_YOLOX`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco datasets/

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/COCO/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 推荐将下载到的模型放在${SAMPLE_ROOT}/weights目录
# 目前支持的模型列表如下：
[yolox-s yolox-l yolox-m yolox-x yolox-darknet yolox-nano yolox-tiny]
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.7章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# ${model_shape[0]}和${model_shape[1]}分别对应输入图片的高和宽
# ${model_type}用以区分模型名称，注意其中yolox-darknet对应model_type为yolov3
python3 lynxi_model_build.py --model ${model_path} \
                             --imgsz ${model_shape[0]} ${model_shape[1]}  \
                             --yolox_model_name ${model_type}

# # 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                             --imgsz ${model_shape[0]} ${model_shape[1]}  \
                             --yolox_model_name ${model_type}
                             --quant \
                             --quant_images ../../../../../../dataset/COCO/quant_image/ 

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${name}为编译生成物
# ${torch_model}为pytorch模型
# ${net_name}为模型名称，注意其中yolox-darknet对应model_type为yolov3
python3 model_compare.py --model ${name} \
                            --torchmodel ${torch_model}  \
                            --net_name ${net_name}  \
                            --imgsz ${model_shape[0]} ${model_shape[1]} 
```

### 2.6 val2017数据集精度验证

* 注意： 如果不是使用一键执行脚本运行，而是单独执行时，需要在以下命令前面加以下操作：
``` bash
export YOLOX_DATADIR='./datasets/'
```

``` bash
# 先验证原始模型
# 比如这里-${model_path}指代 yolox_s.pth, 
# ${model_name}指代模型名称，注意其中yolox-darknet对应model_type为yolov3
python3 lynxi_val.py -n ${model_name} \
                        -b 1 \
                        --conf 0.001 \
                        -c ${model_path} \
                        --fuse \
                        --imgsz ${model_shape[0]} ${model_shape[1]}  

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py -n ${model_name} \
                        -b 1 \
                        --conf 0.001 \
                        -c ${model_path} \
                        --fuse \
                        --imgsz ${model_shape[0]} ${model_shape[1]} 
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model           | Precision | BatchSize  | mAP50  | Framework   | FPS  |
| ------------    | --------- | ---------- | ------ | ----------- | ---  |
| yolox-s         | float32   | 1          | 0.593  | Pytorch     |  -   |
<<<<<<< HEAD
| yolox-s         | float16   | 1          | 0.593  | lyngor      | 116  |
| yolox-s         | int8      | 1          | 0.577  | lyngor      | 129  |
| yolox-l         | float32   | 1          | 0.680  | Pytorch     | ---  |
| yolox-l         | float16   | 1          | 0.680  | lyngor      | 21   |
| yolox-l         | int8      | 1          | 0.669  | lyngor      | 31   |
=======
| yolox-s         | float16   | 1          | 0.593  | lyngor      | 124  |
| yolox-s         | int8      | 1          | 0.577  | lyngor      | 135  |
| yolox-l         | float32   | 1          | 0.680  | Pytorch     | ---  |
| yolox-l         | float16   | 1          | 0.680  | lyngor      | 31   |
| yolox-l         | int8      | 1          | 0.669  | lyngor      | 41   |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
| yolox-m         | float32   | 1          | 0.656  | Pytorch     |  -   |
| yolox-m         | float16   | 1          | 0.656  | lyngor      | 57   |
| yolox-m         | int8      | 1          | 0.643  | lyngor      | 72   |
| yolox-x         | float32   | 1          | 0.692  | Pytorch     |  -   |
<<<<<<< HEAD
| yolox-x         | float16   | 1          | 0.692  | lyngor      | 13   |
| yolox-x         | int8      | 1          | 0.683  | lyngor      | 18   |
=======
| yolox-x         | float16   | 1          | 0.692  | lyngor      | 16   |
| yolox-x         | int8      | 1          | 0.683  | lyngor      | 23   |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
| yolox-darknet   | float32   | 1          | 0.670  | Pytorch     |  -   |
| yolox-darknet   | float16   | 1          | 0.670  | lyngor      | 16   |
| yolox-darknet   | int8      | 1          | 0.659  | lyngor      | 27   |
| yolox-nano      | float32   | 1          | 0.414  | Pytorch     |  -   |
<<<<<<< HEAD
| yolox-nano      | float16   | 1          | 0.414  | lyngor      | 238  |
| yolox-nano      | int8      | 1          | 0.391  | lyngor      | 235  |
| yolox-tiny      | float32   | 1          | 0.503  | Pytorch     |  -   |
| yolox-tiny      | float16   | 1          | 0.503  | lyngor      | 205  |
=======
| yolox-nano      | float16   | 1          | 0.414  | lyngor      | 252  |
| yolox-nano      | int8      | 1          | 0.391  | lyngor      | 247  |
| yolox-tiny      | float32   | 1          | 0.503  | Pytorch     |  -   |
| yolox-tiny      | float16   | 1          | 0.503  | lyngor      | 218  |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd
| yolox-tiny      | int8      | 1          | 0.494  | lyngor      | 220  |
                                                                                                                                                                       
## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
