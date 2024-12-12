# Xception-PyTorch
本例子用于展示`Xception-PyTorch`分类模型转换示例
[Xception-PyTorch](https://github.com/tstandley/Xception-PyTorch)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载数据集
# 根据dataset_url下载数据集，解压数据集到{PROJECT_ROOT}/dataset/ilsvrc2012
# 在本例子目录建立datasets目录，然后建立软链接到数据集
cd datasets
ln -sf ../../../../../../../dataset/ilsvrc2012/ ./datasets/
# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/ilsvrc2012/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/ilsvrc2012/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 下载模型之后重命名为xception.pth并放在weights目录
mv xception-43020ad28.pth xception.pth 
```

### 2.2 一键运行
按照2.1章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.3-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.3 lyngor模型编译

``` bash
# ${model}指代2.2中根据model_url下载模型存放位置
# 编译非量化模型
python3 lynxi_model_build.py --model ${model} \
                             --mean 127.5 127.5 127.5 \
                             --variance 127.5
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# 传入模型以及编译生成物路径
python3 model_compare.py --model $name \
                        --weight $torch_model  \
                        --device 0 \
                        --mean 127.5 127.5 127.5 \
                        --variance 127.5
```

### 2.5 精度比对

``` bash
# ${name}代表待验证模型路径，既可以是pytorch模型也可以是lyngor编译生成物
# ${dataset_dir}代表数据集路径，默认为./datasets/ilsvrc2012/ILSVRC2012_val/
python3 val.py --model ${name} \
                --mean 127.5 127.5 127.5 \
                --variance 127.5    \
                --dataset_root ${dataset_dir}
```
### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model    | Precision | BatchSize  | TOP1     | TOP5     | Framework | FPS |
| -------- | --------- | ---------- | -------- | -------- | --------- | --- |
| Xception | float32   | 1          | 0.66458  | 0.87764  | pytorch   |  -  |
| Xception | float16   | 1          | 0.66464  | 0.87742  | lyngor    | 173 |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
