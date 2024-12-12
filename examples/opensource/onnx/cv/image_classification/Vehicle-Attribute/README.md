# 车辆属性识别

本例子展示了基于百度paddle训练的[车辆属性识别模型](https://github.com/PaddlePaddle/PaddleClas/blob/release/2.4/docs/zh_CN/PULC/PULC_vehicle_attribute.md)，并且包含模型的lyngor编译，精度对比以及编译生成模型推理运行速度测试。

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载数据集
# 根据dataset_url下载数据集，解压数据集到{PROJECT_ROOT}/dataset/Vehicle-Attribute
# 然后生成测试标签
python3 conver.py

# 在本例子目录建立datasets目录，然后建立软链接到数据集
cd datasets
ln -sf {PROJECT_ROOT}/dataset/Vehicle-Attribute/VeRi .

# 如果需要查看模型量化之后精度和性能，请自行在${PROJECT_ROOT}/dataset/Vehicle-Attribute/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于${PROJECT_ROOT}/dataset/Vehicle-Attribute/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 把下载的模型vehicle_attribute_infer.tar放在weights目录
pip3 install paddle2onnx    # 暂时使用onnx而不是paddle进行模型编译
tar -xf vehicle_attribute_infer.tar

# 使用paddle2onnx工具把paddle模型转换为onnx模型
paddle2onnx --model_dir=./vehicle_attribute_infer \
            --params_filename=inference.pdiparams \
            --model_filename=inference.pdmodel \
            --save_file=vehicle_attribute.onnx \
            --opset_version=11 \
            --enable_onnx_checker=True

# 正确完成操作后，在weights目录会保存vehicle_attribute.onnx
```

### 2.2 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.3-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.3 lyngor模型编译

``` bash
# ${model}指代2.2中根据model_url下载模型存放位置
# 编译非量化模型
python3 ${PROJECT_ROOT}/python/lynxi_model_compile.py \
                            --model ${model} \
                            --model_type ONNX   \
                            --input_nodes x \
                            --imgsz 192 256 \
                            --mean 123.68 116.28 103.5 \
                            --variance 57.375

# 编译量化模型
# 这里仅展示量化流程，如果重点展示精度，请替换quant_images目录为实际车辆数据
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 ${PROJECT_ROOT}/python/lynxi_model_compile.py \
                            --model ${model} \
                            --model_type ONNX   \
                            --input_nodes x \
                            --imgsz 192 256 \
                            --mean 123.68 116.28 103.5 \
                            --variance 57.375 \
                            --quant \
                            --quant_images ${PROJECT_ROOT}/dataset/Vehicle-Attribute/quant_image/
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# 传入模型以及编译生成物路径
python3 model_compare.py --model $name \
                        --weight $torch_model  \
                        --device 0 \
                        --mean 123.68 116.28 103.5 \
                        --variance 57.375
```

### 2.5 精度比对

``` bash
# ${name}代表待验证模型路径，既可以是onnx模型也可以是lyngor编译生成物
# ${dataset_dir}代表数据集路径，默认为./datasets/VeRi
python3 val.py --model ${name} \
                --imgsz 192 256 \
                --dataset_root ${dataset_dir}
```
### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model             | Precision | BatchSize  | TOP1     | Framework | FPS  |
| ----------------- | --------- | ---------- | -------- | --------- | ---- |
| vehicle_attribute | float32   | 1          | 0.90569  | pytorch   |  -   |
<<<<<<< HEAD
| vehicle_attribute | float16   | 1          | 0.90638  | lyngor    | 1314 |
| vehicle_attribute | int8      | 1          | 0.70584  | lyngor    | 1367 |
=======
| vehicle_attribute | float16   | 1          | 0.90638  | lyngor    | 1986 |
| vehicle_attribute | int8      | 1          | 0.70584  | lyngor    | 1736 |
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
