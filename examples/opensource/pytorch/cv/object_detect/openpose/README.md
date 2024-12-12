# pytorch-openpose
本例子用于展示`pytorch-openpose`模型转换示例
[pytorch-openpose](https://github.com/Hzzone/pytorch-openpose.git)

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
git clone https://github.com/Hzzone/pytorch-openpose.git
# 切换到指定版本
git checkout 5ee71dc10020403dc3def2bb68f9b77c40337ae2
# 安装python依赖
pip3 install torch==1.9.0 torchvision==0.10.0
pip3 install -r requirements.txt
```

### 2.2 下载模型和数据集

模型下载链接以及数据集下载链接请参考`config`文件夹下配置文件中`model_url`和`dataset_url`
``` shell
# 下载coco2017val测试集
# 根据dataset_url下载coco2017val.zip放到/PROJECT_ROOT/dataset/COCO目录下并解压
# 根据dataset_url下载coco2017labels-pose.zip并解压得到coco-pose文件夹，将coco-pose/annotations/person_keypoints_val2017.json放到/PROJECT_ROOT/dataset/COCO/coco/annotations/目录下

# 为了方便使用，创建软连接
# 请保证当前目录在`openpose`
mkdir datasets
ln -sf ../../../../../../../dataset/COCO/coco datasets/coco

# 如果需要查看模型量化之后精度和性能，请自行在/PROJECT_ROOT/dataset/COCO/目录下建立quant_image文件夹，并放入待量化的图片（简单验证可放入10-20张图片）
# 请确保待量化图片放置于/PROJECT_ROOT/dataset/COCO/quant_image文件夹
# 如果该步骤未进行，则不会编译量化模型

# 请根据model_url下载原始模型
# 推荐将下载到的body_pose_model.pth放在${SAMPLE_ROOT}/weights目录，并修改后缀名为pt
# 请保证当前目录在`openpose`
mv ./weights/body_pose_model.pth ./weights/body_pose_model.pt
mv ./weights/hand_pose_model.pth ./weights/hand_pose_model.pt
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
python3 lynxi_model_build.py --model ${model_path} \
                             --imgsz 184 368  \
                             --mean 128 \
                             --variance 256 \
                             --output_type float32

# 编译量化模式
# 当量化图片未准备或未放置在指定文件夹时，将不编译量化模型
python3 lynxi_model_build.py --model ${model_path} \
                             --imgsz 184 368  \
                             --mean 128 \
                             --variance 256 \
                             --quant \
                             --quant_images ../../../../../../dataset/COCO/quant_image/ \
                             --output_type float32

```

编译完成之后生成物存放在`./runtime/Lyngor_vx.x.x_xxxxx`目录

### 2.5 模型比对

``` bash
# ${model}为编译生成物
# ${name}为pytorch模型
python3 model_compare.py --model ${model} \
                      --torchmodel ${name}   \
                      --mean 128 \
                      --variance 256 \
                      --imgsz 184 368
```
### 2.6 精度验证

``` bash
# 先验证原始模型
# 比如这里${name}指代 body_pose_model.pt
python3 val.py --model ${name} \
               --input ./datasets/coco/images/val2017 \
               --gt_path ./datasets/coco/annotations/person_keypoints_val2017.json \
               --imgsz 184 368

# 编译生成物验证请传入对应模型路径即可（注意需要带'/Net_0/'）
python3 val.py --model ${name} \
               --input ./datasets/coco/images/val2017 \
               --gt_path ./datasets/coco/annotations/person_keypoints_val2017.json \
               --imgsz 184 368
```

### 2.7 性能测试

``` bash
# 使用sdk提供工具可简单进行模型性能测试
/usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
```

## 3. 数据总结
以下是用lyngor1.15.0测试数据
 
| Model           | shape    | Precision | BatchSize  | map50  | Framework | FPS  |
| --------------- | -------- | --------- | ---------- | ------ | --------- | ---  |
| openpose_body   | 368x184  | float32   | 1          | 0.503  | Pytorch   |  -   |
<<<<<<< HEAD
| openpose_body   | 368x184  | float16   | 1          | 0.503  | lyngor    | 54   |
| openpose_body   | 368x184  | int8      | 1          | 0.277  | lyngor    | 109  |
| openpose_hand   | 368x184  | float32   | 1          | --     | Pytorch   |  -   |   
| openpose_hand   | 368x184  | float16   | 1          | --     | lyngor    | 76   |   
| openpose_hand   | 368x184  | int8      | 1          | --     | lyngor    | 152  |    
=======
| openpose_body   | 368x184  | float16   | 1          | 0.503  | lyngor    | 63   |
| openpose_body   | 368x184  | int8      | 1          | 0.277  | lyngor    | 109  |
| openpose_hand   | 368x184  | float32   | 1          | --     | Pytorch   |  -   |   
| openpose_hand   | 368x184  | float16   | 1          | --     | lyngor    | 87   |   
| openpose_hand   | 368x184  | int8      | 1          | --     | lyngor    | 158  |    
>>>>>>> b9e9f87049e5207ccb7392d7230606fdbf3debcd

## 4. 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
