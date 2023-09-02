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
    arch=$2

    msg="start do model: ${model} without quant"
    Info $msg
    python3 lynxi_model_build.py --model ${model} \
                                 --arch ${arch} \
                                 --mean 123.675 116.28 103.53 \
                                 --variance 58.395 57.12 57.375

    if [ $? -ne 0 ]
    then
        msg="${model} without quant failed"
        Error $msg
        exit 1
    else
        msg="${model} without quant success"
        Info $msg
    fi

    quant_images_path=${PROJECT_ROOT}/dataset/ilsvrc2012/quant_image/

    if [ -d ${quant_images_path} ]; then
        count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
        if [ $count -gt 0 ]; then
            msg="start do model: ${model} with quant"
            Info $msg
            python3 lynxi_model_build.py --model ${model} \
                                        --arch ${arch}  \
                                        --mean 123.675 116.28 103.53 \
                                        --variance 58.395 57.12 57.375  \
                                        --quant \
                                        --quant_images ${quant_images_path}

            if [ $? -ne 0 ]
            then
                msg="${model} with quant failed"
                Error $msg
                exit 1
            else
                msg="${model} with quant success"
                Info $msg
            fi
        else
            msg="quant image is none, So skip build quant model."
            Warr $msg
            msg="if you want to build quant model, pls put images to"${quant_images_path}
            Warr $msg
        fi
    else
        msg="quant image is none, So skip build quant model."
        Warr $msg
        msg="if you want to build quant model, pls put images to"${quant_images_path}
        Warr $msg
    fi

}

function Run_compare() {
    torch_model=$1
    arch=$2
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep ${arch})

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to compare: ${name}"
        Info $msg
        python3 model_compare.py --model $name \
                             --weight $torch_model  \
                             --device 0 \
                             --mean 123.675 116.28 103.53 \
                             --variance 58.395 57.12 57.375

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
    torch_model=$1
    arch=$2
    dataset_dir=$3
    if [ -n $SKIP_FRAMEWORK_VAL ] && [[ $SKIP_FRAMEWORK_VAL -ne 0 ]]
    then
        msg="skip framework val"
        Info $msg
        model_list=()
    else
        model_list=(${torch_model})
    fi
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep ${arch})

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 val.py --model ${name} \
                       --mean 123.675 116.28 103.53 \
                       --variance 58.395 57.12 57.375    \
                       --dataset_root ${dataset_dir}

        if [ $? -ne 0 ]
        then
            msg="${name} model val failed"
            Error $msg
            exit 1
        else
            msg="${name} model val success"
            Info $msg
        fi
    done
}

function Run_perf() {
    arch=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep ${arch})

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
runtime_dataset_root='./datasets/ilsvrc2012/ILSVRC2012_val/'
runtime_code_path='./'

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

function check_dataset() {
    source_file=$1
    if [ -f ${runtime_dataset_root}'/ILSVRC2012_val_00000001.JPEG' ]
    then
        Info 'ILSVRC2012 dataset exits'
        return 0
    else
        Warr "pls download dataset from ${source_file} and put to ./datasets/"
        return 1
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

declare -A model_list_dict
model_list_dict["resnet18"]="./weights/resnet18.pth"
model_list_dict["resnet34"]="./weights/resnet34.pth"
model_list_dict["resnet50"]="./weights/resnet50.pth"
# model_list_dict["resnet101"]="./weights/resnet101.pth"
# model_list_dict["resnet152"]="./weights/resnet152.pth"
# model_list_dict["resnext50_32x4d"]="./weights/resnext50_32x4d.pth"
# model_list_dict["resnext101_32x8d"]="./weights/resnext101_32x8d.pth"
# model_list_dict["wide_resnet50_2"]="./weights/wide_resnet50_2.pth"
# model_list_dict["wide_resnet101_2"]="./weights/wide_resnet101_2.pth"

for arch in "${!model_list_dict[@]}";
do
    echo ${arch}
    runtime_model_path=${model_list_dict[${arch}]}
    check_model $runtime_model_path

    # 3. build model
    Build_model $runtime_model_path $arch

    ## 切换模型为torchscript模型，方便对比
    runtime_model_path=${runtime_model_path/%pth/torchscript}
    # 4. model compare
    Run_compare $runtime_model_path $arch

    # 5. model val
    if [[ ${have_dataset} -ne 0 ]]
    then
        Warr "NO dataset, skip model val"
    else
        Run_val $runtime_model_path $arch $runtime_dataset_root
    fi

    # 6. perf model
    Run_perf $arch
done