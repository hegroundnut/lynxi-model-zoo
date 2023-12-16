# BERT
这里使用`transformers`实现bert-tiny、bert-base-uncased、bert-base-chinese、bert-large-uncased四个模型。

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`，`transformers==4.18.0`

## 2. 使用流程

### 2.1 下载模型和数据集

模型下载链接请参考`config`文件夹下配置文件中`model_url`，从中下载文件：`config.json`、`pytorch_model.bin`、`vocab.txt`。将其放入weights目录中对应模型文件夹下。
``` text
weights
├── bert-base-chinese
├── bert-large-uncased
├── bert-tiny
└── bert-base-uncased
    ├── config.json
    ├── pytorch_model.bin
    └── vocab.txt
```

### 2.2 一键运行
按照2.1章节完成模型以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.3-2.5章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.3 lyngor模型编译

``` bash
# ${model}指torch模型与相关配置文件存放位置
# 编译非量化模式
python3 apu_build.py --model $model \
                     --max_seq_length 128

# 编译量化模式
暂无
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# ${lyngor_model_path}为编译生成物路径
# ${torch_model_path}为pytorch模型加载路径  
python3 model_compare.py --lyngor_model_path $name \
                         --torch_model_path $torch_model \
                         --max_seq_length 128   \
                         --max_token_index $max_tokens_index            
```

### 2.5 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerf $name 1000
```

## 3. 数据总结

|        Model       | Precision | BatchSize  |      MSE    | Framework |   FPS    |
|--------------------|-----------| ---------- |-------------|---------- |----------|
| bert-tiny          | float32   | 1          |   -----     | Pytorch   |----------|
| bert-tiny          | float16   | 1          |  4.146e-06  | lyngor    |   796    |
| bert-base-uncased  | float32   | 1          |   -----     | Pytorch   |----------|
| bert-base-uncased  | float16   | 1          |   0.0001    | lyngor    |    37    |
| bert-large-uncased | float32   | 1          |   -----     | Pytorch   |----------|
| bert-large-uncased | float16   | 1          |   0.0061    | lyngor    |    12    |
| bert-base-chinese  | float32   | 1          |   -----     | Pytorch   |----------|
| bert-base-chinese  | float16   | 1          |  5.913e-05  | lyngor    |    37    |

注：MSE衡量lyngor模型输出与torch模型输出间的均方误差。

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
