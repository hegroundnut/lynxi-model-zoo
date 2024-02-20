# yolor
本例子用于展示`yolor`模型转换示例
[yolor](https://github.com/WongKinYiu/yolor.git)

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
git checkout f290aa808a6974f07d157434f05fe993cb2667de
# 合入patch修改
git am ../patch/0001-fix_yolor_build.patch --ignore-whitespace
# 如果运行失败请查看错误log，咨询相关开发人员
# 安装相关依赖
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载coco2017val数据集
# 请根据dataset_url链接下载coco2017val.zip到/PROJECT_ROOT/dataset/COCO目录下并解压

# 为了方便使用，创建软连接
# 请保证当前目录在`yolor`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco datasets/coco
** 注意：如果使用了其它工程带有的coco2017val数据集，需要先删除val2017.cache
rm ./datasets/coco/val2017.cache

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/COCO/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 推荐将下载到的模型放在${SAMPLE_ROOT}/weights目录
# 目前支持的模型列表如下：
[yolor_csp_x 
 yolor-d6-paper-570 yolor-e6-paper-564 
 yolor-p6-paper-541 yolor-w6-paper-555]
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
# ${model_name}指模型的简短名称，比如yolor-e6
# 编译非量化非x7模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name}    \
                                --post_mode 0

# 编译非量化x7模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name}    \
                                --post_mode 1

# 编译量化非x7模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name}    \
                                --quant \
                                --quant_images ../../../../../../dataset/COCO/quant_image/ \
                                --post_mode 0

# 编译量化x7模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape}   \
                                --arch ${model_name}    \
                                --quant \
                                --quant_images ../../../../../../dataset/COCO/quant_image/ \
                                --post_mode 1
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
# 比如这里${name}指代 yolor-e6-paper-564.pt
python3 val.py --data ./yolor/data/coco.yaml \
                --weight ${name} \
                --img-size $input_shape    \
                --device 0      \
                --batch-size 1

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 val.py --data ./yolor/data/coco.yaml \
                --weight ${name} \
                --img-size $input_shape    \
                --device 0      \
                --batch-size 1
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 100
```

## 3. 数据总结

(注： 其中x7模式精度低一些原因主要在于x7模式在nms阶段不能设置multi_label，其余测试和原始工程一致，multi_label=True)
| Model                                      | Precision | BatchSize  | map50 | Framework | FPS  |
| -----------------------------------------  | --------- | ---------- | ----  | --------- | ---  |
| yolor-w6                                   | float32   | 1          | 0.728 | Pytorch   |  -   |
| yolor-p6                                   | float32   | 1          | 0.716 | Pytorch   |  -   |
| yolor-e6                                   | float32   | 1          | 0.742 | Pytorch   |  -   |
| yolor-d6                                   | float32   | 1          | 0.701 | Pytorch   |  -   |
| yolor_csp_x                                | float32   | 1          | 0.693 | Pytorch   |  -   |
| yolor_csp_x_pytorch_b1_h640_w640           | float16   | 1          | 0.693 | lyngor    |  10  |
| yolor_csp_x_pytorch_b1_h640_w640_quant     | int8      | 1          | 0.678 | lyngor    |  13  |
| yolor_csp_x_pytorch_b1_h640_w640_x7        | float16   | 1          | 0.688 | lyngor    |  12  |
| yolor_csp_x_pytorch_b1_h640_w640_x7_quant  | int8      | 1          | 0.674 | lyngor    |  16  |
| yolor-e6_pytorch_b1_h1280_w1280            | float16   | 1          | 0.737 | lyngor    |   1  |
| yolor-e6_pytorch_b1_h1280_w1280_quant      | int8      | 1          | 0.720 | lyngor    |   1  |
| yolor-e6_pytorch_b1_h1280_w1280_x7         | float16   | 1          | 0.731 | lyngor    |   1  |
| yolor-e6_pytorch_b1_h1280_w1280_x7_quant   | int8      | 1          | 0.715 | lyngor    |   1  |
| yolor-d6_pytorch_b1_h1280_w1280            | float16   | 1          | 0.742 | lyngor    |   1  |
| yolor-d6_pytorch_b1_h1280_w1280_quant      | int8      | 1          | 0.728 | lyngor    |   1  |
| yolor-d6_pytorch_b1_h1280_w1280_x7         | float16   | 1          | 0.735 | lyngor    |   1  |
| yolor-d6_pytorch_b1_h1280_w1280_x7_quant   | int8      | 1          | 0.722 | lyngor    |   1  |
| yolor-w6_pytorch_b1_h1280_w1280            | float16   | 1          | 0.728 | lyngor    |   2  |
| yolor-w6_pytorch_b1_h1280_w1280_quant      | int8      | 1          | 0.709 | lyngor    |   2  |
| yolor-w6_pytorch_b1_h1280_w1280_x7         | float16   | 1          | 0.721 | lyngor    |   2  |
| yolor-w6_pytorch_b1_h1280_w1280_x7_quant   | int8      | 1          | 0.702 | lyngor    |   3  |
| yolor-p6_pytorch_b1_h1280_w1280            | float16   | 1          | 0.716 | lyngor    |   2  |
| yolor-p6_pytorch_b1_h1280_w1280_quant      | int8      | 1          | 0.701 | lyngor    |   3  |
| yolor-p6_pytorch_b1_h1280_w1280_x7         | float16   | 1          | 0.709 | lyngor    |   2  |
| yolor-p6_pytorch_b1_h1280_w1280_x7_quant   | int8      | 1          | 0.694 | lyngor    |   3  |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
