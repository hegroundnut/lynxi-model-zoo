# Person_reID
本例子用于展示`Person_reID`分类模型转换示例
[Person_reID](https://github.com/layumi/Person_reID_baseline_pytorch.git)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码
请根据`config`文件夹下配置文件中`code_url`下载代码到当前目录，请保留代码`git`

``` shell
# 请先进入代码目录之后再进行后续操作
# 该部分内容包含在run.sh中的check_code部分，如果想自己手动分步执行各个流程，请先手动执行打patch操作！！！
# 首次执行之后，后面可跳过本步骤
# 切换到patch指定提交
git checkout 20153488c1048ae01ebb30f18022d372a939a8c7
# 合入patch修改
git am ../patch/0001-add-args.patch --ignore-whitespace
pip3 install pretrainedmodels "timm>=0.6.0"
# 如果运行失败请查看错误log，咨询相关开发人员
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载数据集
# 根据dataset_url下载数据集，解压数据集到{PROJECT_ROOT}/dataset/Market
# 在本例子目录建立datasets目录，然后建立软链接到数据集
cd datasets
ln -sf ../../../../../../../dataset/Market datasets/Market
python3 Person_reID_baseline_pytorch/prepare.py --dataset_path datasets/Market

# 请根据model_url下载原始模型
# 下载模型并解压后,放在weights目录，并对目标模型重命名
mv weights/model/ft_ResNet50/net_last.pth weights/model/ft_ResNet50/ft_ResNet50_last.pth
```

### 2.3 一键运行
按照2.1章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# ${model}指代2.2中根据model_url下载模型存放位置
# ${config}指代${model}同级目录的yaml文件
# 编译非量化模型
python3 lynxi_model_build.py --model_path ${model} \
                             --config_path ${config} \
                             --batch_size ${batch_size} \
                             --input_nodes x \
                             --imgsz 256 128 \
                             --mean 123.675 116.28 103.53 \
                             --variance 58.395 57.12 57.375
```
编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# 传入模型以及编译生成物路径
python3 model_compare.py --model $name \
                         --model_path ${torch_model} \
                         --config_path ${config} \
                         --mean 123.675 116.28 103.53 \
                         --variance 58.395 57.12 57.375
```

### 2.5 精度比对

``` bash
# ${name}代表待验证模型路径，既可以是pytorch模型也可以是lyngor编译生成物
# ${dataset_dir}代表数据集路径
python3 val.py --model_path ${name}  \
               --test_dir ${dataset_dir} \
               --batchsize ${batch_size} \
               --config_path ${config}

# 根据产生的 pytorch_result.mat 计算指标值
python3 Person_reID_baseline_pytorch/evaluate.py
```
### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerf2 $name 1000
```

## 3. 数据总结

| Model       | Precision | BatchSize  | Rank@1   | Rank@5   | Rank@10   | mAP      | Framework | FPS |
| ----------- | --------- | ---------- | -------- | -------- | --------- | -------- | --------- | --- |
| Person_reID | float32   | 1          | 0.88509  | 0.95041  | 0.969121  | 0.71332  | pytorch   |  -  |
| Person_reID | float16   | 1          | 0.88509  | 0.95041  | 0.968527  | 0.71302  | lyngor    | 230 |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
