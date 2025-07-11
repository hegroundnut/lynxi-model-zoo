# mobilenetv1-cifar100
本例子用于展示`mobilenet-cifar100`模型转换示例。
[仓库链接](https://github.com/weiaicunzai/pytorch-cifar100.git)
[论文链接](https://arxiv.org/abs/1704.04861)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

请根据`config`文件夹下配置文件中`code_url`下载代码到当前目录，请保留代码`git`

``` shell
# 请先进入代码目录之后再进行后续操作
# 该部分内容包含在run.sh中的check_code部分
# 首次执行之后，后面可跳过本步骤
# 切换到指定版本
git checkout 11d8418f415b261e4ae3cb1ffe20d06ec95b98e4
```

### 2.2 下载模型和数据集

此模型暂时不提供官方下载链，需要自行训练获取。此外，模型使用的cifar100数据集已在源代码的/data文件夹中，无需额外下载。

训练模型的流程如下：
``` bash
#请先进入源代码目录（/pytorch-cifar100）之后再进行后续操作
# 如要对mobilenet进行模型训练，进行以下脚本：

python train.py -net mobilenet

# 如想使用gpu进行训练，可在以上脚本中添加gpu参数：

python train.py -net mobilenet -gpu

# 在完成模型训练后，模型会被保存至源代码目录的./checkpoint文件夹中
# 推荐下载./checkpoint文件夹中后缀为best的.pth文件（eg. mobilenet-124-best.pth），并且重命名为 mobilenetv1-cifar100.pth，放在项目根目录的/weights目录下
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
# 均值及方差均来自`/pytorch-cifar100/conf`文件夹中的global_settings文件
python3 lynxi_model_build.py --model ${model} \
                                --imgsz 32 32  \
                                --mean 0.5070751592371323, 0.48654887331495095, 0.4409178433670343 \
                                --variance 0.2673342858792401, 0.2564384629170883, 0.27615047132568404 

# 编译量化模式
暂无
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
python3 model_compare.py --model $name \
                            --mean 0.5070751592371323, 0.48654887331495095, 0.4409178433670343 \
                            --variance 0.2673342858792401, 0.2564384629170883, 0.27615047132568404 \
                            --imgsz 32 32 \
```
### 2.6 cifar100数据集精度验证

``` bash
# 先验证原始模型
# 比如这里${name}指代 mobilenet.pth
python3 val.py --model_path ${name} \
               --weights ${runtime_model_path}

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 val.py --model_path ${name} \
               --weights ${runtime_model_path}
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 100000
```

## 3. 数据总结

|     Model     | Precision | BatchSize  |    top1   |    top5   |Framework | FPS  |
| ------------- | --------- | ---------- | --------- | --------- |--------- | ---- |
|   mobilenet   | float16   |     1      |  65.980   |  89.440   | Pytorch  |  -   |
|   mobilenet   | float16   |     1      |  67.250   |  89.950   | lyngor   | 3967 |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
