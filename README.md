# lynxi-model-zoo

本目录主要汇集了由[北京灵汐科技](https://lynxi.com/)完成适配的开源深度学习模型。在各模型文件夹下，用户可以找到配套的适配、转换、测试代码，也可基于此修改和训练模型，并部署到灵汐平台。

# 环境准备

该工程需要依赖[北京灵汐科技](https://lynxi.com/)软硬件，编译转换需要Lyngor，测试需要SDK和硬件，请提前联系[销售/售前](sales@lynxi.com)获取并安装。模型在转换过程中需要安装对应的python库环境，因此强烈推荐安装virtualenv（或者conda），在python虚拟环境中进行验证。
- [x] python36 python38 python310
- [ ] virtualenv
- [x] lyngor
- [x] lynsdk
- [x] lyndriver

当前发布版本使用匹配软件版本如下：
- LynSDK&LynDriver V1.20.3
- Lyngor V1.19.2

``` shell
git clone http://git.lynxi.com:8929/application/lynxi-model-zoo.git
cd lynxi-model-zoo

# 创建并激活虚拟环境
virtualenv venv
source venv/bin/activate

# 如果下载过慢，请自行切换pypi源
pip3 install -r requirements.txt
# 获取并安装lyngor
pip3 install lyngor-x.x.x.x-cp36-cp36m-linux_x86_64.whl
```


# 模型支持列表

- 分类模型

|Algorithm|Framework|Model Name|Input Shape|fp16|int8|
| :---: | :---: | :---: | :--- | :---: | :---: |
|DenseNet|Caffe|[DenseNet121](examples/opensource/caffe/cv/image_classification/DenseNet121/)<br>[DenseNet201](examples/opensource/caffe/cv/image_classification/DenseNet201/)|[1,3,224,224]<br>[1,3,224,224]|⚫<br>⚫|⚫<br>⚫|
|Inception-v1|Pytorch|[Inception-v1](examples/opensource/pytorch/cv/image_classification/inceptionv1/)|[1,3,224,224]|⚫|⚫|
|Inception-v2|Caffe|[Inception-v2](examples/opensource/caffe/cv/image_classification/inception-v2/)|[1,3,224,224]|⚫|⚫|
|Inception-v3|Caffe|[Inception-v3](examples/opensource/caffe/cv/image_classification/inception-v3/)|[1,3,299,299]|⚫|⚫|
|Inception-v4|Caffe|[Inception-v4](examples/opensource/caffe/cv/image_classification/inception-v4/)|[1,3,299,299]|⚫|⚫|
|MobileNet-v1|Caffe|[MobileNet-v1](examples/opensource/caffe/cv/image_classification/MobileNet-v1/)|[1,3,224,224]|⚫|⚫|
|MobileNet-v2|Caffe|[MobileNet-v2](examples/opensource/caffe/cv/image_classification/MobileNet-v2/)|[1,3,224,224]|⚫|⚫|
|Resnet|Caffe|[Resnet18](examples/opensource/caffe/cv/image_classification/ResNet-18/)<br>[Resnet50](examples/opensource/caffe/cv/image_classification/ResNet-50/)|[1,3,224,224]<br>[1,3,224,224]|⚫<br>⚫|⚫<br>⚫|
|Resnet|Pytorch|[Resnet18](examples/opensource/pytorch/cv/image_classification/resnet/)<br>[Resnet34](examples/opensource/pytorch/cv/image_classification/resnet/)<br>[Resnet50](examples/opensource/pytorch/cv/image_classification/resnet/)<br>[Resnet101](examples/opensource/pytorch/cv/image_classification/resnet/)|[1,3,224,224]<br>[1,3,224,224]<br>[1,3,224,224]<br>[1,3,224,224]|⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫|
|SqueezeNet-V1.0|Caffe|[SqueezeNet-V1.0](examples/opensource/caffe/cv/image_classification/SqueezeNet_v1.0/)|[1,3,227,227]|⚫|⚫|
|SqueezeNet-V1.1|Caffe|[SqueezeNet-V1.1](examples/opensource/caffe/cv/image_classification/SqueezeNet_v1.1/)|[1,3,227,227]|⚫|⚫|
|SENet|Caffe|[SE_Resnet50](examples/opensource/caffe/cv/image_classification/SENet/)|[1,3,225,225]|⚫|⚫|
|VGG|Caffe|[VGG16](examples/opensource/caffe/cv/image_classification/VGG/)|[1,3,224,224]|⚫|⚫|
|RepVGG|Pytorch|[RepVGG-A0](examples/opensource/pytorch/cv/image_classification/RepVGG/)<br>[RepVGGplus-L2pse](examples/opensource/pytorch/cv/image_classification/RepVGG/)|[1,3,224,224]<br>[1,3,224,224]|⚫<br>⚫|⚫<br>⚫|
|shufflenetv2|Pytorch|[shufflenetv2_x0.5](examples/opensource/pytorch/cv/image_classification/shufflenet_v2/)<br>[shufflenetv2_x1](examples/opensource/pytorch/cv/image_classification/shufflenet_v2/)|[1,3,224,224]<br>[1,3,224,224]|⚫<br>⚫|⚫<br>⚫|
|vit|Pytorch|[vit-base-patch16](examples/opensource/pytorch/cv/image_classification/vit/)|[1,3,224,224]|⚫|⚫|
|Person-Attribute|Pytorch|[Person-Attribute-resnet50](examples/opensource/pytorch/cv/image_classification/Person-Attribute/)|[1,3,288,144]|⚫|⚫|
|Person_reID|Pytorch|[Person_reID-resnet50](examples/opensource/pytorch/cv/image_classification/Person_reID/)|[1,3,256,128]|⚫|-|
|Vehicle-Attribute|ONNX|[Vehicle-Attribute](examples/opensource/onnx/cv/image_classification/Vehicle-Attribute/)|[1,3,192,256]|⚫|⚫|
|face_recognition_arcface|ONNX|[face_recognition_arcface](examples/opensource/onnx/cv/face_recognition/arcface/)|[1,3,112,112]|⚫|⚫|
|face_attribute|ONNX|[face_attribute](examples/opensource/onnx/cv/face_attribute/insightface/)|[1,3,96,96]|⚫|⚫|
|plate-recognition|Caffe|[plate-recognition](examples/opensource/caffe/cv/image_classification/Plate_recognition/)|[1,3,40,160]|⚫|⚫|


- 目标检测

|Algorithm|Framework|Model Name|Input Shape|fp16|int8|
| :---: | :---: | :---: | :--- | :---: | :---: |
|YOLOv2|Caffe|[yolov2](examples/opensource/caffe/cv/object_detect/yolov2/)|[1,3,416,416]<br>[1,3,608,608]|⚫<br>⚫|⚫<br>⚫|
|YOLOv3|Caffe|[yolov3](examples/opensource/caffe/cv/object_detect/yolov3/)|[1,3,416,416]<br>[1,3,608,608]|⚫<br>⚫|⚫<br>⚫|
|YOLOv3|Keras|[yolov3](examples/opensource/keras/cv/object_detect/yolov3/)|[1,3,416,416]|⚫|⚫|
|YOLOv4|Pytorch|<br>[yolov4](examples/opensource/pytorch/cv/object_detect/YOLOv4/)<br><br>[yolov4-tiny](examples/opensource/pytorch/cv/object_detect/YOLOv4/)<br>[yolov4-csp](examples/opensource/pytorch/cv/object_detect/YOLOv4/)<br>[yolov4-csp-swish](examples/opensource/pytorch/cv/object_detect/YOLOv4/)<br>[yolov4-csp-x-swish](examples/opensource/pytorch/cv/object_detect/YOLOv4/)|[1,3,320,320]<br>[1,3,416,416]<br>[1,3,512,512]<br>[1,3,416,416]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|YOLOv4|ONNX|<br><br>[yolov4](examples/opensource/onnx/cv/object_detect/YOLOv4/)<br><br><br>[yolov4-tiny](examples/opensource/onnx/cv/object_detect/YOLOv4/)<br>[yolov4-csp](examples/opensource/onnx/cv/object_detect/YOLOv4/)<br>[yolov4-csp-swish](examples/opensource/onnx/cv/object_detect/YOLOv4/)<br>[yolov4-csp-x-swish](examples/opensource/onnx/cv/object_detect/YOLOv4/)|[1,3,320,320]<br>[1,3,416,416]<br>[1,3,512,512]<br>[1,3,608,608]<br>[1,3,640,640]<br>[1,3,416,416]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|YOLOv4|Tensorflow|<br><br>[yolov4](examples/opensource/tensorflow/cv/object_detect/YOLOv4/)<br><br><br>[yolov4-tiny](examples/opensource/tensorflow/cv/object_detect/YOLOv4/)|[1,3,320,320]<br>[1,3,416,416]<br>[1,3,512,512]<br>[1,3,608,608]<br>[1,3,640,640]<br>[1,3,416,416]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|YOLOv5|Pytorch|[yolov5n](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5s](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5s-relu](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5s-leakyrelu](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5m](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5l](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5x](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5n6](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)<br>[yolov5s6](examples/opensource/pytorch/cv/object_detect/ultralytics_yolov5/)|[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,1280,1280]<br>[1,3,1280,1280]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|YOLOv6|Pytorch|[yolov6n](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6s](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6m](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6l](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6s_mbla](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6m_mbla](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6l_mbla](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6x_mbla](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6n6](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6s6](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6m6](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)<br>[yolov6l6](examples/opensource/pytorch/cv/object_detect/meituan_yolov6/)|[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,1280,1280]<br>[1,3,1280,1280]<br>[1,3,1280,1280]<br>[1,3,1280,1280]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|YOLOv7|Pytorch|[yolov7](examples/opensource/pytorch/cv/object_detect/yolov7/)<br>[yolov7x](examples/opensource/pytorch/cv/object_detect/yolov7/)<br>[yolov7-tiny](examples/opensource/pytorch/cv/object_detect/yolov7/)<br>[yolov7-w6](examples/opensource/pytorch/cv/object_detect/yolov7/)<br>[yolov7-e6](examples/opensource/pytorch/cv/object_detect/yolov7/)<br>[yolov7-d6](examples/opensource/pytorch/cv/object_detect/yolov7/)<br>[yolov7-e6e](examples/opensource/pytorch/cv/object_detect/yolov7/)|[1,3,640,640]<br>[1,3,640,640]<br>[1,3,320,320]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,1280,1280]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|YOLOv8|Pytorch|[yolov8n](examples/opensource/pytorch/cv/object_detect/yolov8/)<br>[yolov8s](examples/opensource/pytorch/cv/object_detect/yolov8/)<br>[yolov8m](examples/opensource/pytorch/cv/object_detect/yolov8/)<br>[yolov8l](examples/opensource/pytorch/cv/object_detect/yolov8/)<br>[yolov8x](examples/opensource/pytorch/cv/object_detect/yolov8/)|[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]|⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|YOLOX|Pytorch|[YOLOX-nano](examples/opensource/pytorch/cv/object_detect/Megvii_YOLOX)<br>[YOLOX-tiny](examples/opensource/pytorch/cv/object_detect/Megvii_YOLOX/)<br>[YOLOX-s](examples/opensource/pytorch/cv/object_detect/Megvii_YOLOX/)<br>[YOLOX-darknet](examples/opensource/pytorch/cv/object_detect/Megvii_YOLOX/)<br>[YOLOX-m](examples/opensource/pytorch/cv/object_detect/Megvii_YOLOX/)<br>[YOLOX-l](examples/opensource/pytorch/cv/object_detect/Megvii_YOLOX/)<br>[YOLOX-x](examples/opensource/pytorch/cv/object_detect/Megvii_YOLOX/)|[1,3,416,416]<br>[1,3,416,416]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|SSD|Pytorch|[ssd300_v2](examples/opensource/pytorch/cv/object_detect/ssd/)|[1,3,300,300]|⚫|⚫|
|FCOS|Pytorch|[FCOS_imprv_R_50](examples/opensource/pytorch/cv/object_detect/FCOS/)|[1,3,800,1280]|⚫|⚫|
|Face_Pytorch|Pytorch|[Face_Pytorch](examples/opensource/pytorch/cv/object_detect/Face_Pytorch/)|[1,3,112,112]|⚫|⚫|
|ppyoloe|ONNX|[ppyoloe_plus_crn_s](examples/opensource/onnx/cv/object_detect/ppyoloe)<br>[ppyoloe_plus_crn_m](examples/opensource/onnx/cv/object_detect/ppyoloe)<br>[ppyoloe_plus_crn_l](examples/opensource/onnx/cv/object_detect/ppyoloe)<br>[ppyoloe_plus_crn_x](examples/opensource/onnx/cv/object_detect/ppyoloe)<br>[ppyoloe_crn_s](examples/opensource/onnx/cv/object_detect/ppyoloe)<br>[ppyoloe_crn_m](examples/opensource/onnx/cv/object_detect/ppyoloe)<br>[ppyoloe_crn_l](examples/opensource/onnx/cv/object_detect/ppyoloe)<br>[ppyoloe_crn_x](examples/opensource/onnx/cv/object_detect/ppyoloe)|[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]<br>[1,3,640,640]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|openpose|Pytorch|[openpose_body](examples/opensource/pytorch/cv/object_detect/openpose/)<br>[hand-pose](examples/opensource/pytorch/cv/object_detect/openpose/)|[1,3,184,368]<br>[1,3,184,368]|⚫<br>⚫|⚫<br>⚫|
|alphaPose|ONNX|[halpe26_fast_res50](examples/opensource/onnx/cv/object_detect/AlphaPose/)|[1,3,256,192]|⚫|⚫|
|yolov5-pose|Pytorch|[yolov5s6_pose_640_ti_lite](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)<br>[yolov5s6_pose_960_ti_lite](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)<br>[yolov5s6_pose_1280_ti_lite](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)<br>[yolov5m6_pose_640_ti_lite](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)<br>[yolov5m6_pose_960_ti_lite](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)<br>[yolov5s6_pose_640](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)<br>[yolov5m6_pose_960](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)<br>[yolov5l6_pose_960](examples/opensource/pytorch/cv/object_detect/yolov5-pose/)|[1,3,640,640]<br>[1,3,960,960]<br>[1,3,1280,1280]<br>[1,3,640,640]<br>[1,3,960,960]<br>[1,3,640,640]<br>[1,3,960,960]<br>[1,3,960,960]|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫<br>⚫|
|yolov8-pose|Pytorch|[yolov8n-pose](examples/opensource/pytorch/cv/object_detect/yolov8-pose/)<br>[yolov8s-pose](examples/opensource/pytorch/cv/object_detect/yolov8-pose/)|[1,3,480,640]<br>[1,3,480,640]|⚫<br>⚫|-<br>-|
|YOLOv5-LPRNet|Pytorch|[yolov5-plate-detect](examples/opensource/pytorch/cv/object_detect/yolov5-LPRNet-Licence-Recognition/)|[1,3,384,640]|⚫|⚫|
|Chinese_license_plate_detection|Pytorch|[yolov5-plate-detect](examples/opensource/pytorch/cv/object_detect/yolov5-plate-detect/)|[1,3,384,640]|⚫|⚫|
|yolov5-fire_smoke|Pytorch|[yolov5-fire_smoke](examples/opensource/pytorch/cv/object_detect/yolov5-fire_smoke/)|[1,3,640,640]|⚫|⚫|
|yolov5-face_mask|Pytorch|[yolov5-face_mask](examples/opensource/pytorch/cv/object_detect/yolov5-face_mask/)|[1,3,640,640]|⚫|⚫|
|yolov5-face-detect|Pytorch|[yolov5s-face-detect](examples/opensource/pytorch/cv/object_detect/yolov5-face-detect/)|[1,3,640,640]|⚫|⚫|
|yolov7-face-detect|Pytorch|[yolov7s-face-detect](examples/opensource/pytorch/cv/object_detect/yolov7-face-detect/)|[1,3,640,640]|⚫|⚫|
|retinaface|Pytorch|[retinaface_resnet50](examples/opensource/pytorch/cv/object_detect/retinaface/)|[1,3,800,1280]|⚫|⚫|
|scrfd|ONNX|[scrfd_500m](examples/opensource/onnx/cv/face_detect/scrfd/)|[1,3,640,640]<br>[1,3,800,1280]|⚫<br>⚫|⚫<br>⚫|
|paddlepaddle-OCRv3|ONNX|[ch_PP-OCRv3_det](examples/opensource/onnx/cv/ocr/paddlepaddle/)<br>[ch_ppocr_mobile_v2.0_cls](examples/opensource/onnx/cv/ocr/paddlepaddle/)<br>[ch_PP-OCRv3_rec](examples/opensource/onnx/cv/ocr/paddlepaddle/)|[1,3,736,1280]<br>[1,3,48,320]<br>[1,3,48,320]|⚫<br>⚫<br>⚫|-<br>-<br>-|

- 图像分割

|Algorithm|Framework|Model Name|Input Shape|fp16|int8|
| :---: | :---: | :---: | :--- | :---: | :---: |
|UNet-carvana|Pytorch|[UNet-carvana](examples/opensource/pytorch/cv/segmentation/UNet/)|[1,3,128,128]|⚫|⚫|
|unet-voc|Pytorch|[unet_vgg_voc](examples/opensource/pytorch/cv/segmentation/unet_voc/)<br>[unet_resnet50_voc](examples/opensource/pytorch/cv/segmentation/unet_voc/)|[1,3,512,512]<br>[1,3,512,512]|⚫<br>⚫|⚫<br>⚫|
|yolov5-seg|Pytorch|[yolov5n-seg](examples/opensource/pytorch/cv/segmentation/yolov5-seg)<br>[yolov5s-seg](examples/opensource/pytorch/cv/segmentation/yolov5-seg)|[1,3,640,640]<br>[1,3,640,640]|⚫<br>⚫|⚫<br>⚫|
|yolov8-seg|Pytorch|[yolov8n-seg](examples/opensource/pytorch/cv/segmentation/yolov8-seg)<br>[yolov8s-seg](examples/opensource/pytorch/cv/segmentation/yolov8-seg)|[1,3,640,640]<br>[1,3,640,640]|⚫<br>⚫|-<br>-|


- NLP

|Algorithm|Framework|Model Name|Input Shape|fp16|int8|
| :---: | :---: | :---: | :--- | :---: | :---: |
|Bert|Pytorch|[bert-tiny](examples/opensource/pytorch/nlp/bert/)<br>[bert-base-uncased](examples/opensource/pytorch/nlp/bert/)<br>[bert-base-chinese](examples/opensource/pytorch/nlp/bert/)<br>[bert-large-uncased](examples/opensource/pytorch/nlp/bert/)|{[1,128],[1,128],[1,128]}<br>{[1,128],[1,128],[1,128]}<br>{[1,128],[1,128],[1,128]}<br>{[1,128],[1,128],[1,128]}|⚫<br>⚫<br>⚫<br>⚫|-<br>-<br>-<br>-|


- 其它

|Algorithm|Framework|Model Name|Input Shape|fp16|int8|
| :---: | :---: | :---: | :--- | :---: | :---: |
|SeAFusion|Pytorch|[SeAFusion](examples/opensource/pytorch/cv/image_fusion/SeAFusion/)|{[1,1,480,640],[1,1,480,640]}|⚫|-|
|Real-ESRGAN|Pytorch|[RealESRGAN_x4plus_anime_6B](examples/opensource/pytorch/cv/image_enhance/Real-ESRGAN/)|[1,3,256,256]|⚫|-|
|DeepSort|Pytorch|[osnet_x0_25_market1501](examples/opensource/pytorch/cv/tracking/yolov5-deepsort/)|[1,3,256,128]|⚫|⚫|
|STSGCN|Pytorch|[STSGCN_PEMS04](examples/opensource/pytorch/tsf/trafficflow/stsgcn)|[1,12,307,1]|⚫|-|


## 免责声明

您明确了解并同意，本例程中的软件、数据或者模型由第三方提供并负责维护。在本例程中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用本例程中的软件、数据或者模型可能导致的所有风险将由您自行承担。
