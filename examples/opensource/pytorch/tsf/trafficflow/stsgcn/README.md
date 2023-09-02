# STSGCN
本例子用于展示STSGCN模型转换示例，使用STSGCN预测交通流量，测试数据集为PEMS04，原模型可参考 [STSGCN](https://github.com/SmallNana/STSGCN_Pytorch)
## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor>=1.13.3`

## 2. 使用流程
### 2.1 下载源代码
请根据`config`文件夹下配置文件中`code_url`下载代码到当前目录，请保留代码`git`
``` shell
# 首次运行之后，后续都不需要再次运行
# 下载代码
git clone https://github.com/SmallNana/STSGCN_Pytorch.git
# 安装相关依赖
pip3 install -r requirements.txt

# 进入代码目录
cd ./STSGCN_Pytorch

# 切换到patch指定提交
git checkout 87c8adbf0db2e24d2ffa2ecac11da7a36bcae51c
# 合入patch修改
git am ../patch/0001-stsgcn-patch-v2.patch --ignore-whitespace
```
### 2.1 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 源代码中自带数据集以及模型，请根据model_url以及dataset_url检查对应目录
# 执行数据预处理函数
# 进入 STSGCN_Pytorch
python3 generate_datasets.py --output_dir ./data/processed/PEMS04/ --traffic_df_filename ./data/PEMS04/PEMS04.npz

# 为了方便使用，创建软连接
# 请保证当前目录在`stsgcn`
mkdir datasets
ln -sf ../STSGCN_Pytorch/data datasets

# 模型准备
# 请保证当前目录在`stsgcn`
mkdir weights
ln -sf ../STSGCN_Pytorch/garage/PEMSD4/Val_MAE_20.91_best_model.pth ./weights/STSGCN_PEMS04.pth
```

### 2.2 一键运行
按照2.1章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.3-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```

### 2.3 lyngor模型编译

``` bash
# ${model_path}指模型weights文件夹下pth文件存放位置
# ${model_config}指config文件夹下PEMS04.conf模型配置文件
# 编译非量化模式
python3 lynxi_model_build.py --model_config $model_config \
                             --model $model_path \
                             --batch_size $batch_size

# 编译量化模式
暂无
```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.4 模型比对

``` bash
# ${model}为编译生成物
# ${torchmodel}为pytorch模型
# ${model_config}指config文件夹下PEMS04.conf模型配置文件
python3 model_compare.py --lyngor_model_path $name \
                         --torch_model_path $torch_model \
                         --batch_size $batch_size \
                         --model_config 
python3 model_compare.py --model $name \
                         --torchmodel $torch_model \
                         --batch_size $batch_size \
                         --model_config $model_config                
```

### 2.5 示例数据集精度验证

``` bash
# 先验证原始模型
python3 lynxi_val.py --model ${name} \
                     --model_config ${model_config}\
                     --batch_size $batch_size

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 lynxi_val.py --model ${name} \
                     --model_config ${model_config}\
                     --batch_size $batch_size
```

### 2.6 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model                       | Precision | BatchSize  | MAE |  MAPE | RMSE | Framework |   FPS    |
|-----------------------------|-----------| ---------- |-----     |-----     |-----     | --------- |----------|
| STSGCN_PEMS04                      | float32   | 1          | 21.52    | 14.46%    | 34.14    | Pytorch   |----------|
| STSGCN_PEMS04                      | float16   | 1          | 21.52    | 14.45%    | 34.14    | lyngor    | 38       |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。