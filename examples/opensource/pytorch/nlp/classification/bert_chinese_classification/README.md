# bert_chinese_classification

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor>=1.11.9`

## 2. 使用流程

### 2.1 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 获取原始模型
# 1. 根据model_url下载模型
# 2. 自训练模型：使用 model.py 中定义的BertClassifier模型结构进行训练。
#              推荐模型保存方式：torch.save()。
#              推荐训练数据集下载地址：http://thuctc.thunlp.org/，
# 将torch模型重命名为bert_chinese_classification.pth并放在weights目录

# 获取验证数据
# 新建datasets目录，从dataset_url处下载cnews.val.txt数据集，并放至datasets目录下。
```

### 2.2 一键运行
按照2.1章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.3-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.3 lyngor模型编译

``` bash
# ${model}指模型weights文件夹下pth文件存放位置
# 编译非量化模式
python3 apu_build.py --model $model \
                     --max_seq_length 128 \
                     --batch_size $batch_size

# 编译量化模式
暂无
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# ${lyngor_model_path}为编译生成物
# ${torch_model_path}为pytorch模型
python3 model_compare.py --lyngor_model_path $name \
                         --torch_model_path $torch_model \
                         --batch_size $batch_size                   
```

### 2.5 示例数据集精度验证

``` bash
# 先验证原始模型
python3 lynxi_val.py --dataset_path  './datasets/example.txt' \
                     --model ${name} \
                     --batch_size $batch_size

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py --dataset_path  './datasets/example.txt' \
                     --model ${name} \
                     --batch_size $batch_size
```

### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerf $name 1000
```

## 3. 数据总结

| Model                       | Precision | BatchSize  | accuracy | Framework |   FPS    |
|-----------------------------|-----------| ---------- |----------| --------- |----------|
| bert_chinese_classification | float32   | 1          | 81.64    | Pytorch   |----------|
| bert_chinese_classification | float16   | 1          | 76.84    | lyngor    | 41       |
| bert_chinese_classification | float16   | 4          | 76.84    | lyngor    | 28*4     |

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
