# ppyoloe
本例子用于展示`ppyoloe`模型转换示例
[ppyoloe](https://github.com/PaddlePaddle/PaddleDetection.git)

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
git checkout release/2.6
# 安装相关依赖
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载coco2017val数据集
# 请根据dataset_url链接下载coco2017val.zip到/PROJECT_ROOT/dataset/COCO目录下并解压

# 为了方便使用，创建软连接
# 请保证当前目录在`ppyoloe`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco datasets/coco

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/WiderFace/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 推荐将下载到的ppyoloe_plus_crn_s_80e_coco.pdparams ppyoloe_plus_crn_m_80e_coco.pdparams ppyoloe_plus_crn_l_80e_coco.pdparams ppyoloe_plus_crn_x_80e_coco.pdparams放在${SAMPLE_ROOT}/weights目录

# 需要先导出paddle模型到推理模型，然后再导出到onnx模型，这里仅演示ppyoloe_plus_crn_s_80e_coco.pdparams的导出方式，其余模型仅需要更改weight名称以及config名称即可：
# 如果未安装paddle2onnx，请先执行以下命令：
pip3 install paddle2onnx

# 导出paddle模型到推理模式
cd PaddleDetection/
python tools/export_model.py -c ./configs/ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml -o weights=../weights/ppyoloe_plus_crn_s_80e_coco.pdparams exclude_post_process=True use_gpu=False  --output_dir ../weights

# 导出onnx模型，此时应该在./ppyoloe/weights目录进行操作
cd ../weights
paddle2onnx --model_dir ppyoloe_plus_crn_s_80e_coco/ --model_filename model.pdmodel --params_filename model.pdiparams --save_file ./ppyoloe_plus_crn_s_80e_coco.onnx --opset_version 11 --input_shape_dict="{'x':[1,3,640,640]}" --enable_onnx_checker True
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
# 编译非量化模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --imgsz ${input_shape} ${input_shape} 

# 编译量化模式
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
# ${name}为onnx模型
# ${input_shape}用于设置模型输入尺寸
python3 model_compare.py --apu-model ${model} \
                      --onnx-model ${name}   \
                      --imgsz $input_shape $input_shape   \
                      --variance 255
```
### 2.6 coco2017val数据集精度验证

``` bash
# 先验证原始模型
# 比如这里${name}指代 ppyoloe_plus_crn_s_80e_coco.onnx
# ${runtime_dataset_root}指的是coco数据存放路径
python3 val.py --model {name} \
                --dataset ${runtime_dataset_root} \
                --imgsz $input_shape $input_shape    \
                --batch_size 1

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 val.py --model {name} \
                --dataset ${runtime_dataset_root} \
                --imgsz $input_shape $input_shape    \
                --batch_size 1
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model                                                  | Precision | BatchSize  | map.50:.95 | Framework | FPS  |
| -----------------------------------------------------  | --------- | ---------- | ---------  | --------- | ---  |
| ppyoloe_crn_s_300e_coco                                | float32   | 1          |    0.333   | ONNX      |  -   |
| ppyoloe_crn_m_300e_coco                                | float32   | 1          |    0.403   | ONNX      |  -   |
| ppyoloe_crn_l_300e_coco                                | float32   | 1          |    0.433   | ONNX      |  -   |
| ppyoloe_crn_x_300e_coco                                | float32   | 1          |    0.455   | ONNX      |  -   |
| ppyoloe_plus_crn_s_coco                                | float32   | 1          |    0.436   | ONNX      |  -   |
| ppyoloe_plus_crn_m_coco                                | float32   | 1          |    0.497   | ONNX      |  -   |
| ppyoloe_plus_crn_l_coco                                | float32   | 1          |    0.528   | ONNX      |  -   |
| ppyoloe_plus_crn_x_coco                                | float32   | 1          |    0.547   | ONNX      |  -   |
| ppyoloe_crn_s_300e_coco_b1_h640_w640                   | float16   | 1          |    0.333   | lyngor    |  111 |
| ppyoloe_crn_s_300e_coco_b1_h640_w640_quant             | int8      | 1          |    0.300   | lyngor    |  121 |
| ppyoloe_crn_m_300e_coco_b1_h640_w640                   | float16   | 1          |    0.404   | lyngor    |  54  |
| ppyoloe_crn_m_300e_coco_b1_h640_w640_quant             | int8      | 1          |    0.386   | lyngor    |  67  |
| ppyoloe_crn_l_300e_coco_b1_h640_w640                   | float16   | 1          |    0.434   | lyngor    |  32  |
| ppyoloe_crn_l_300e_coco_b1_h640_w640_quant             | int8      | 1          |    0.406   | lyngor    |  44  |
| ppyoloe_crn_x_300e_coco_b1_h640_w640                   | float16   | 1          |    0.454   | lyngor    |  16  |
| ppyoloe_crn_x_300e_coco_b1_h640_w640_quant             | int8      | 1          |    0.433   | lyngor    |  23  |
| ppyoloe_plus_crn_s_80e_coco_b1_h640_w640               | float16   | 1          |    0.436   | lyngor    |  94  |
| ppyoloe_plus_crn_s_80e_coco_b1_h640_w640_quant         | int8      | 1          |    0.420   | lyngor    |  98  |
| ppyoloe_plus_crn_m_80e_coco_b1_h640_w640               | float16   | 1          |    0.498   | lyngor    |  46  |
| ppyoloe_plus_crn_m_80e_coco_b1_h640_w640_quant         | int8      | 1          |    0.483   | lyngor    |  55  |
| ppyoloe_plus_crn_l_80e_coco_b1_h640_w640               | float16   | 1          |    0.528   | lyngor    |  24  |
| ppyoloe_plus_crn_l_80e_coco_b1_h640_w640_quant         | int8      | 1          |    0.513   | lyngor    |  34  |
| ppyoloe_plus_crn_x_80e_coco_b1_h640_w640               | float16   | 1          |    0.547   | lyngor    |   9  |
| ppyoloe_plus_crn_x_80e_coco_b1_h640_w640_quant         | int8      | 1          |    0.534   | lyngor    |  13  |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
