#!/bin/bash

SAMPLE_ROOT=${PWD}
PROJECT_ROOT=${SAMPLE_ROOT}'/../../../../../../'

# Log functions
function Error() {
    msg=${*:1}
    echo -e "\e[31m[ERROR] ${msg} \e[0m"
}

function Info() {
    msg=${*:1}
    echo -e "\e[32m[INFO] ${msg} \e[0m"
}

function Warr() {
    msg=${*:1}
    echo -e "\e[33m[Warrning] ${msg} \e[0m"
}

# compile model
function Build_model() {
    model=$1

    msg="start do model: ${model} without quant"
    Info $msg
    python3 lynxi_model_build.py --model ${model} \
                                 --imgsz 640 640 \
                                 --mean 127.5 \
                                 --variance 128.0

    if [ $? -ne 0 ]
    then
        msg="${model} without quant failed"
        Error $msg
        exit 1
    else
        msg="${model} without quant success"
        Info $msg
    fi

    # quant_images_path=${PROJECT_ROOT}/dataset/WiderFace/quant_image/

    # if [ -d ${quant_images_path} ]; then
    #     count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
    #     if [ $count -gt 0 ]; then
    #         msg="start do model: ${model} with quant"
    #         Info $msg
    #         python3 lynxi_model_build.py --model ${model} \
    #                                      --imgsz 640 640 \
    #                                      --mean 127.5 \
    #                                      --variance 128.0 \
    #                                      --quant \
    #                                      --quant_images ${quant_images_path}

    #         if [ $? -ne 0 ]
    #         then
    #             msg="${model} with quant failed"
    #             Error $msg
    #             exit 1
    #         else
    #             msg="${model} with quant success"
    #             Info $msg
    #         fi
    #     else
    #         msg="quant image is none, So skip build quant model."
    #         Warr $msg
    #         msg="if you want to build quant model, pls put images to"${quant_images_path}
    #         Warr $msg
    #     fi
    # else
    #     msg="quant image is none, So skip build quant model."
    #     Warr $msg
    #     msg="if you want to build quant model, pls put images to"${quant_images_path}
    #     Warr $msg
    # fi

}

function Run_compare() {
    onnx_model=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(pip3 list | grep lyngor | awk '{print$2}' |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path})

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to compare: ${name}"
        Info $msg
        python3 lyncompare.py --lynxi_model $name \
                              --onnx_model $onnx_model \
                              --imgsz 640 640 \
                              --mean 127.5 \
                              --variance 128.0

        if [ $? -ne 0 ]
        then
            msg="${name} model compare failed"
            Error $msg
            exit 1
        else
            msg="${name} model compare success"
            Info $msg
        fi
    done
}

function Run_val() {
    onnx_model=$1
    resuls_folde='./infer_results'
    # SKIP_FRAMEWORK_VAL=1
    if [ -n $SKIP_FRAMEWORK_VAL ] && [[ $SKIP_FRAMEWORK_VAL -ne 0 ]]
    then
        msg="skip framework val"
        Info $msg
        model_list=()
    else
        model_list=(${onnx_model}) 
    fi
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(pip3 list | grep lyngor | awk '{print$2}' |xargs bash -c 'ls ./runtime | grep ${0}')
    
    model_names=$(ls ${model_path})
    
    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 lynxi_val.py --dataset_folder ${runtime_dataset_root/images} \
                             --model_path ${name} \
                             --imgsz 640 640 \
                             --mean 127.5 \
                             --variance 128.0 \
                             --save_folder ${resuls_folde}

        if [ $? -ne 0 ]
        then
            msg="${name} run widerface val failed"
            Error $msg
            exit 1
        else
            msg="${name} run widerface val success"
            Info $msg
        fi
        # widerface_evaluate路径根据与当前目录的相对路径进行设置
        cd ./widerface_evaluate 
        if [ ! -f bbox.cpython-36m-x86_64-linux-gnu.so ]
        then
            # build
            python3 setup.py build_ext --inplace
        fi

        python3 ./evaluation.py -p $SAMPLE_ROOT/${resuls_folde} \
                               -g ./ground_truth
        cd $SAMPLE_ROOT

    done
}

function Run_perf() {
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(pip3 list | grep lyngor | awk '{print$2}' |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path})

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="${name} start to perf:"
        Info $msg
        /usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
    done
}

# 0. default config
runtime_dataset_root='./datasets/WIDER_val'
runtime_model_path='./weights/scrfd.onnx'
runtime_code_path='./insightface/detection/scrfd'

function check_dataset() {
    source_file=$1
    if [ -f ${runtime_dataset_root}'/images/0--Parade/0_Parade_marchingband_1_104.jpg' ]
    then
        Info 'widerface dataset exits'
        return 0
    else
        Warr "pls download dataset from ${source_file} and put to ./datasets/"
        return 1
    fi
}

function check_model() {
    source_file=$1
    if [ -f ${runtime_model_path} ]
    then
        Info "${runtime_model_path} exits"
    else
        Error "pls download ${source_file} and put to ./weights/"
        exit 1
    fi
}

function check_code() {
    source_file=$1
    if [ -d ${runtime_code_path} ]
    then
        Info 'start to prepare code'
        cd ${runtime_code_path}

        git checkout 8822b11052edac083bec09249f2f779f2061c10f

        cd ..
    else
        Warr "pls download scrfd code from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config file
while getopts ":f:" OPT;
do
    case $OPT in
        f) file_conf="$OPTARG";;
    esac
done
source $file_conf

# 2. check config and evn
check_dataset $dataset_url
have_dataset=$?

check_code $code_url

if [ $? -ne 0 ]
then
    Error 'scrfd code check failed'
fi

check_model $model_url

# 3. build model
Build_model $runtime_model_path

# 4. model compare
Run_compare $runtime_model_path

# 5. model eva
if [ $have_dataset -ne 0 ]
then
    Warr 'dataset not exit, so skip model eva'
else
    Run_val $runtime_model_path
fi

# 6. perf model
Run_perf
