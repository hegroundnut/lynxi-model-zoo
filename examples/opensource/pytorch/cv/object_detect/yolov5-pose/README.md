# yolov5-pose
本例子用于展示`yolov5-pose`模型转换示例
[yolov5-pose](https://github.com/TexasInstruments/edgeai-yolov5.git)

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
git checkout yolo-pose
# 合入patch修改
git am ../patch/0001-fix_lynxi_build.patch --ignore-whitespace
# 如果运行失败请查看错误log，咨询相关开发人员
# 安装相关依赖
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载coco2017val测试集
# 根据dataset_url下载coco2017labels-pose.zip放到/PROJECT_ROOT/dataset/COCO目录下并解压得到coco-pose文件夹
# 根据dataset_url下载coco2017val.zip放到/PROJECT_ROOT/dataset/COCO目录下并解压得到coco文件夹
# 删除coco-pose中的image空目录，将coco中的image软链到coco-pose中
rm -rf ${PROJECT_ROOT}/dataset/COCO/coco-pose/images
ln -sf ${PROJECT_ROOT}/dataset/COCO/coco/images ${PROJECT_ROOT}/dataset/COCO/coco-pose/

# 为了方便使用，创建软连接
# 请保证当前目录在`yolov5-pose`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco-pose ./datasets/coco-pose

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/COCO/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 推荐将下载到的模型放在${SAMPLE_ROOT}/weights目录并进行重命名
# 比如yolov5s6_640_60p7_85p3_kpts_head_6x_dwconv_3x3_lr_0p01/weights/last.pt
# 需要重命名为yolov5s6_pose_640.pt
# 目前支持的模型列表如下：
[yolov5s6_pose_640_ti_lite yolov5s6_pose_960_ti_lite yolov5s6_pose_1280_ti_lite 
 yolov5m6_pose_640_ti_lite yolov5m6_pose_960_ti_lite
 yolov5s6_pose_640 yolov5m6_pose_960 yolov5l6_pose_960]
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.7章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# ${input_shape}用于设置模型输入尺寸
# 编译非量化非x7模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}

# 编译量化非x7模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --quant \
                                --quant_images ../../../../../../dataset/COCO/quant_image/

```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为pytorch模型
# ${input_shape}用于设置模型输入尺寸
python3 model_compare.py --model ${model} \
                      --weight ${name}   \
                      --imgsz $input_shape $input_shape   \
                      --variance 255
```
### 2.6 coco2017val数据集精度验证

``` bash
# 先验证原始模型
# 比如这里${name}指代 yolov5s6_pose_640.pt
python3 val.py --data ./edgeai-yolov5/data/coco_kpts.yaml \
                --weight ${name} \
                --img-size $input_shape    \
                --device 0  \
                --batch-size 1  \
                --kpt-label

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 val.py --data ./edgeai-yolov5/data/coco_kpts.yaml \
                --weight ${name} \
                --img-size $input_shape    \
                --device 0  \
                --batch-size 1  \
                --kpt-label
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model                                                   | Precision | BatchSize  | map50 | Framework | FPS  |
| ------------------------------------------------------  | --------- | ---------- | ----  | --------- | ---  |
| yolov5s6_pose_640_ti_lite                               | float32   | 1          | 0.822 | Pytorch   |  -   |
| yolov5s6_pose_960_ti_lite                               | float32   | 1          | 0.856 | Pytorch   |  -   |
| yolov5s6_pose_1280_ti_lite                              | float32   | 1          | 0.856 | Pytorch   |  -   |
| yolov5m6_pose_640_ti_lite                               | float32   | 1          | 0.868 | Pytorch   |  -   |
| yolov5m6_pose_960_ti_lite                               | float32   | 1          | 0.887 | Pytorch   |  -   |
| yolov5s6_pose_640                                       | float32   | 1          | 0.854 | Pytorch   |  -   |
| yolov5m6_pose_960                                       | float32   | 1          | 0.893 | Pytorch   |  -   |
| yolov5l6_pose_960                                       | float32   | 1          | 0.900 | Pytorch   |  -   |
| yolov5s6_pose_640_ti_lite_pytorch_b1                    | float16   | 1          | 0.823 | lyngor    |  213 |
| yolov5s6_pose_640_ti_lite_pytorch_b1_quant              | int8      | 1          | 0.818 | lyngor    |  288 |
| yolov5s6_pose_960_ti_lite_pytorch_b1                    | float16   | 1          | 0.856 | lyngor    |  64  |
| yolov5s6_pose_960_ti_lite_pytorch_b1_quant              | int8      | 1          | 0.853 | lyngor    |  77  |
| yolov5s6_pose_1280_ti_lite_pytorch_b1                   | float16   | 1          | 0.856 | lyngor    |  17  |
| yolov5s6_pose_1280_ti_lite_pytorch_b1_quant             | int8      | 1          | 0.852 | lyngor    |  20  |
| yolov5m6_pose_640_ti_lite_pytorch_b1                    | float16   | 1          | 0.868 | lyngor    |  84  |
| yolov5m6_pose_640_ti_lite_pytorch_b1_quant              | int8      | 1          | 0.865 | lyngor    |  148 |
| yolov5m6_pose_960_ti_lite_pytorch_b1                    | float16   | 1          | 0.887 | lyngor    |  19  |
| yolov5m6_pose_960_ti_lite_pytorch_b1_quant              | int8      | 1          | 0.879 | lyngor    |  28  |
| yolov5s6_pose_640_pytorch_b1                            | float16   | 1          | 0.855 | lyngor    |  85  |
| yolov5s6_pose_640_pytorch_b1_quant                      | int8      | 1          | 0.842 | lyngor    |  93  |
| yolov5m6_pose_960_pytorch_b1                            | float16   | 1          | 0.893 | lyngor    |  15  |
| yolov5m6_pose_960_pytorch_b1_quant                      | int8      | 1          | 0.880 | lyngor    |  19  |
| yolov5l6_pose_960_pytorch_b1                            | float16   | 1          | 0.886 | lyngor    |  6   |
| yolov5l6_pose_960_pytorch_b1_quant                      | int8      | 1          | 0.897 | lyngor    |  8   |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
