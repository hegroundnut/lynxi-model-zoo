# U版yolov5
本例子用于展示`ultralytics`版本`Yolov5`模型转换示例
原始工程链接[Yolov5](https://github.com/ultralytics/yolov5.git)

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
git checkout v7.0
# 合入patch修改
git am ../patch/0001-yolov5_fix_5dims_permute.patch --ignore-whitespace
# 如果运行失败请查看错误log，咨询相关开发人员
# 安装相关依赖
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载coco2017val数据集
# 请根据dataset_url链接下载coco2017val.zip到/PROJECT_ROOT/dataset/COCO目录下并解压

# 为了方便使用，创建软连接(这样可以不需要更改yolov5代码中coco.yml文件)
# 请保证当前目录在`ultralytics_yolov5`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco datasets/coco

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/COCO/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型，并把yolov5s.pt放在./weights/yolov5s.pt
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.7章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model_path}指代2.2中根据model_url下载模型存放位置
# 编译非量化非x7模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --post_mode 0

# 编译非量化x7模式
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --post_mode 1

# 编译量化非x7模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --quant \
                                --quant_images ../../../../../../dataset/COCO/quant_image/ \
                                --post_mode 0

# 编译量化x7模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                                --variance 255 \
                                --quant \
                                --quant_images ../../../../../../dataset/COCO/quant_image/ \
                                --post_mode 1
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为pytorch模型
python3 lyncompare.py --model ${model} \
                      --torchmodel ${name}   \
                      --variance 255
```

### 2.6 coco2017val数据集精度验证

``` bash
# 先验证原始模型
# 比如这里${name}指代 yolov5s.pt
python3 lynxi_val.py --data ./yolov5/data/coco.yaml \
                        --weights ${name} \
                        --batch-size 1 --device cpu

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py --data ./yolov5/data/coco.yaml \
                        --weights ${name} \
                        --batch-size 1 --device cpu
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model           | Precision | BatchSize  | mAP50  | Framework   | FPS  |
| ------------    | --------- | ---------- | ------ | ----------- | ---  |
| yolov5s_v6.0    | float32   | 1          | 0.546  | Pytorch     |  -   |
| yolov5n_v6.0    | float32   | 1          | 0.454  | Pytorch     |  -   |
| yolov5m_v6.0    | float32   | 1          | 0.631  | Pytorch     |  -   |
| yolov5l_v6.0    | float32   | 1          | 0.662  | Pytorch     |  -   |
| yolov5s_v6.1    | float32   | 1          | 0.561  | Pytorch     |  -   |
| yolov5n_v6.1    | float32   | 1          | 0.451  | Pytorch     |  -   |
| yolov5m_v6.1    | float32   | 1          | 0.633  | Pytorch     |  -   |
| yolov5l_v6.1    | float32   | 1          | 0.665  | Pytorch     |  -   |
| yolov5s_v6.2    | float32   | 1          | 0.561  | Pytorch     |  -   |
| yolov5n_v6.2    | float32   | 1          | 0.451  | Pytorch     |  -   |
| yolov5m_v6.2    | float32   | 1          | 0.633  | Pytorch     |  -   |
| yolov5l_v6.2    | float32   | 1          | 0.665  | Pytorch     |  -   |
| yolov5s_v7.0    | float32   | 1          | 0.561  | Pytorch     |  -   |
| yolov5s-1280_v7.0      | float32   | 1   | 0.484  | Pytorch     |  -   |   
| yolov5s-relu_v7.0      | float32   | 1   | 0.533  | Pytorch     |  -   |   
| yolov5s-leakyrelu_v7.0 | float32   | 1   | 0.554  | Pytorch     |  -   |   
| yolov5n_v7.0    | float32   | 1          | 0.451  | Pytorch     |  -   |
| yolov5m_v7.0    | float32   | 1          | 0.633  | Pytorch     |  -   |
| yolov5l_v7.0    | float32   | 1          | 0.665  | Pytorch     |  -   |
| yolov5x_v7.0    | float32   | 1          | 0.684  | Pytorch     |  -   |
| yolov5n6_v7.0   | float32   | 1          | 0.536  | Pytorch     |  -   |
| yolov5s6_v7.0   | float32   | 1          | 0.628  | Pytorch     |  -   |
| yolov5m6_v7.0   | float32   | 1          | 0.686  | Pytorch     |  -   |   
| yolov5x6_v7.0   | float32   | 1          | 0.721  | Pytorch     |  -   |    
| yolov5x_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.684  | lyngor    | 11  |
| yolov5x_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.657  | lyngor    | 16  |
| yolov5x_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.683  | lyngor    | 12  |
| yolov5x_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.658  | lyngor    | 19  |
| yolov5l_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.662  | lyngor    | 25  |
| yolov5l_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.641  | lyngor    | 37  |
| yolov5l_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.662  | lyngor    | 30  |
| yolov5l_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.641  | lyngor    | 47  |
| yolov5l_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.665  | lyngor    | 25  |
| yolov5l_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.63   | lyngor    | 37  |
| yolov5l_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.665  | lyngor    | 30  |
| yolov5l_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.63   | lyngor    | 47  |
| yolov5l_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.665  | lyngor    | 25  |
| yolov5l_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.63   | lyngor    | 37  |
| yolov5l_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.665  | lyngor    | 30  |
| yolov5l_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.63   | lyngor    | 47  |
| yolov5l_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.665  | lyngor    | 25  |
| yolov5l_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.63   | lyngor    | 37  |
| yolov5l_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.665  | lyngor    | 30  |
| yolov5l_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.63   | lyngor    | 47  |
| yolov5m_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.631  | lyngor    | 55  |
| yolov5m_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.608  | lyngor    | 68  |
| yolov5m_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.631  | lyngor    | 68  |
| yolov5m_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.607  | lyngor    | 91  |
| yolov5m_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.633  | lyngor    | 55  |
| yolov5m_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.6    | lyngor    | 68  |
| yolov5m_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.633  | lyngor    | 68  |
| yolov5m_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.598  | lyngor    | 91  |
| yolov5m_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.633  | lyngor    | 55  |
| yolov5m_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.6    | lyngor    | 68  |
| yolov5m_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.633  | lyngor    | 68  |
| yolov5m_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.598  | lyngor    | 91  |
| yolov5m_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.633  | lyngor    | 55  |
| yolov5m_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.6    | lyngor    | 68  |
| yolov5m_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.633  | lyngor    | 68  |
| yolov5m_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.598  | lyngor    | 91  |
| yolov5n_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.454  | lyngor    | 209 |
| yolov5n_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.421  | lyngor    | 202 |
| yolov5n_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.454  | lyngor    | 325 |
| yolov5n_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.42   | lyngor    | 313 |
| yolov5n_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.451  | lyngor    | 209 |
| yolov5n_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.395  | lyngor    | 203 |
| yolov5n_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.449  | lyngor    | 325 |
| yolov5n_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.395  | lyngor    | 313 |
| yolov5n_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.451  | lyngor    | 209 |
| yolov5n_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.395  | lyngor    | 203 |
| yolov5n_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.449  | lyngor    | 325 |
| yolov5n_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.395  | lyngor    | 313 |
| yolov5n_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.451  | lyngor    | 209 |
| yolov5n_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.395  | lyngor    | 203 |
| yolov5n_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.449  | lyngor    | 325 |
| yolov5n_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.395  | lyngor    | 313 |
| yolov5s_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.546  | lyngor    | 131 |
| yolov5s_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.524  | lyngor    | 139 |
| yolov5s_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.546  | lyngor    | 193 |
| yolov5s_v6.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.524  | lyngor    | 215 |
| yolov5s_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.561  | lyngor    | 131 |
| yolov5s_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.531  | lyngor    | 139 |
| yolov5s_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.561  | lyngor    | 193 |
| yolov5s_v6.1_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.53   | lyngor    | 215 |
| yolov5s_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.561  | lyngor    | 131 |
| yolov5s_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.531  | lyngor    | 139 |
| yolov5s_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.561  | lyngor    | 193 |
| yolov5s_v6.2_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.53   | lyngor    | 215 |
| yolov5s_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000              | float16   | 1          | 0.561  | lyngor    | 131 |
| yolov5s_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant        | int8      | 1          | 0.531  | lyngor    | 139 |
| yolov5s_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7           | float16   | 1          | 0.561  | lyngor    | 193 |
| yolov5s_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant     | int8      | 1          | 0.53   | lyngor    | 215 |
| yolov5s_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000            | float16   | 1          | 0.484  | lyngor    | 13  | 
| yolov5s_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_quant      | int8      | 1          | 0.437  | lyngor    | 14  |   
| yolov5s_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7         | float16   | 1          | 0.483  | lyngor    | 15  |   
| yolov5s_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7_quant   | int8      | 1          | 0.435  | lyngor    | 16  | 
| yolov5s-relu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000               | float16   | 1    | 0.533  | lyngor    | 222 |   
| yolov5s-relu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant         | int8      | 1    | 0.528  | lyngor    | 284 |   
| yolov5s-relu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7            | float16   | 1    | 0.533  | lyngor    | 263 |   
| yolov5s-relu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant      | int8      | 1    | 0.528  | lyngor    | 351 |   
| yolov5s-leakyrelu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000          | float16   | 1    | 0.554  | lyngor    | 217 |   
| yolov5s-leakyrelu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_quant    | int8      | 1    | 0.362  | lyngor    | 263 |   
| yolov5s-leakyrelu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7       | float16   | 1    | 0.554  | lyngor    | 254 |   
| yolov5s-leakyrelu_v7.0_b1_h640_w640_c3_iuint8_ofloat16_0000_x7_quant | int8      | 1    | 0.362  | lyngor    | 316 |   
| yolov5n6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000           | float16   | 1          | 0.536  | lyngor    | 21  |
| yolov5n6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_quant     | int8      | 1          | 0.488  | lyngor    | 21  |
| yolov5n6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7        | float16   | 1          | 0.535  | lyngor    | 25  |
| yolov5n6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7_quant  | int8      | 1          | 0.49   | lyngor    | 24  |
| yolov5s6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000           | float16   | 1          | 0.628  | lyngor    |  8  |
| yolov5s6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_quant     | int8      | 1          | 0.591  | lyngor    |  9  |
| yolov5s6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7        | float16   | 1          | 0.627  | lyngor    |  9  |
| yolov5s6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7_quant  | int8      | 1          | 0.59   | lyngor    | 10  |
| yolov5m6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000           | float16   | 1          | 0.686  | lyngor    |  7  |  
| yolov5m6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_quant     | int8      | 1          | 0.631  | lyngor    |  8  |  
| yolov5m6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7        | float16   | 1          | 0.686  | lyngor    |  7  |  
| yolov5m6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7_quant  | int8      | 1          | 0.630  | lyngor    | 10  |  
| yolov5x6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000           | float16   | 1          | 0.721  | lyngor    |  2  |  
| yolov5x6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_quant     | int8      | 1          | 0.684  | lyngor    |  2  |  
| yolov5x6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7        | float16   | 1          | 0.720  | lyngor    |  2  |  
| yolov5x6_v7.0_b1_h1280_w1280_c3_iuint8_ofloat16_0000_x7_quant  | int8      | 1          | 0.684  | lyngor    |  2  |  

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
