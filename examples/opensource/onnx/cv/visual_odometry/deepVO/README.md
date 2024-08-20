# DeepVo
本例子用于展示`DeepVo`模型转换示例
[DeepVo](https://github.com/ChiWeiHsiao/DeepVO-pytorch.git)
说明： 该示例使用pytorch工程导出onnx模型，从onnx模型进行编译和后续流程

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
git checkout bb43825e54b0d96d40bfe8b30013d5438f607908
# 打入patch
git am ../patch/0001-fix_5dim_error.patch
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 暂无数据集验证


# 请根据model_url下载原始模型
# 推荐将下载到的模型放在${SAMPLE_ROOT}/weights目录
# 进行重命名或者创建软连接
ln t000102050809_v04060710_im184x608_s5x7_b8_rnn1000_optAdagrad_lr0.0005.model.train deepvo_im184x608_s5x7.pt
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、结果比对、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.4 lyngor模型编译

``` bash
# 这里为了方便编译，修改输入5维[1, 6, 3, 184, 608]为4维[1, 6, 3, 184 * 608]
# 不影响理解和输入数据排布
# ${model_path}指代2.2中根据model_url下载模型存放位置
# 编译非量化
python3 lynxi_model_build.py --model ${model_path}

```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为pytorch模型
python3 model_compare.py --model ${model} \
                      --weight ${name}
```

### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 100
```

## 3. 数据总结

| Model                       | Precision | BatchSize  | mse_loss | Framework | FPS  |
| --------------------------- | --------- | ---------- | -------  | --------- | ---  |
| deepvo_im184x608_s5x7       | float16   | 1          | 0.00329  |  lyngor   |  5   |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
