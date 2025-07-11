# Real-ESRGAN

### 简介

这是基于pytorch 通用图像/视频恢复的实用算法。详情请阅读以下论文：
- [Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](https://arxiv.org/abs/2107.10833)

## 1. 环境搭建

关于基本环境准备请在仓库主页面环境准备中查看，本例程默认认为已经按照需求安装好了配套版本`lynxi-driver`，`lynxi-sdk`，`lyngor`

## 2. 使用流程

### 2.1 下载源代码

``` bash
# 此时目录应该在examples/opensource/pytorch/cv/image_enhance/Real-ESRGAN
# 根据config文件夹下配置文件中的code_url下载官方仓库代码，注意需要保留原始git信息
git clone https://github.com/xinntao/Real-ESRGAN.git
cd Real-ESRGAN
git checkout v0.3.0
pip3 install "basicsr>=1.4.2"
```

确保运行代码或者脚本之前已经将`python`虚拟环境已经激活（本机或者docker则不需要管）

### 2.2 下载模型和数据集

* 1. 模型下载链接以接请参考`config`文件夹下配置文件中`model_url`
``` bash
# 下载模型
# 放到./weights目录下
# 此时目录应该在examples/opensource/pytorch/cv/image_enhance/Real-ESRGAN
mkdir weights
即 ./weights/RealESRGAN_x4plus_anime_6B.pth
```

### 2.3 一键运行
按照2.1和2.2章节完成数据集、模型、代码以及环境配置之后，可以直接使用一键脚本完成模型编译、精度验证、性能测试（对应2.4-2.6章节）

``` bash
bash run.sh -f ./config/user.conf
```
### 2.4 lyngor模型编译

``` bash
# model表示待编译的pytorch模型，batch_size表示编译的batch数
python3 lynxi_model_build.py --model ${model} \
                                --imgsz 256 256 \
                                --input_type uint8 \
                                --batch_size ${batch_size}
```

脚本执行完成之后会输出模型编译是否成功以及生成物保存路径，默认生成物存放在`./runtime`目录。

### 2.4 原始模型与编译生成物输出对比

``` bash
# 编译生成物验证请传入对应模型路径:name 即可（注意需要带'/Net_0/'）
python3 model_compare.py --model $name \
                        --weight $torch_model  \
                        --device 0
```


### 2.5 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结

| Model                         | shape  | Precision | BatchSize | mIoU  | Framework | FPS   |
| ----------------------------- | ------ | --------- | --------- | ------| --------- | ----- |
| RealESRGAN_x4plus_anime_6B    |  256   | float32   | 1         | -     | Pytorch   | -     |
| RealESRGAN_x4plus_anime_6B    |  256   | float16   | 1         | -     | lyngor    | 0.4   |


## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
