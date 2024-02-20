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
                                 --input_nodes input.1 \
                                 --batch_size ${batch_size} \
                                 --imgsz 112 112    \
                                 --mean 127.5   \
                                 --variance 127.5

    if [ $? -ne 0 ]
    then
        msg="${model} without quant failed"
        Error $msg
        exit 1
    else
        msg="${model} without quant success"
        Info $msg
    fi

    quant_images_path='./datasets/quant_image/'

    if [ -d ${quant_images_path} ]; then
        count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
        if [ $count -gt 0 ]; then
            msg="start do model: ${model} with quant"
            Info $msg
            python3 lynxi_model_build.py --model ${model} \
                                        --input_nodes input.1  \
                                        --batch_size ${batch_size} \
                                        --imgsz 112 112    \
                                        --mean 127.5   \
                                        --variance 127.5   \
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
    onnx_model=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 lyncompare.py --onnx-model ${onnx_model} \
                              --apu-model ${name}   \
                              --imgsz 112 112   \
                              --mean 127.5 \
                              --variance 127.5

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
    dataset_dir=$2
    if [ -n $SKIP_FRAMEWORK_VAL ] && [[ $SKIP_FRAMEWORK_VAL -ne 0 ]]
    then
        msg="skip framework val"
        Info $msg
        model_list=()
    else
        model_list=(${onnx_model})
    fi

    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 verification.py --weights ${name} \
                                --bin-path ${dataset_dir}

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
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "_b${batch_size}")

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
runtime_dataset_root='./datasets/face_recognition/'
runtime_model_path='./weights/w600k_mbf.onnx'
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
    if [ -f ${runtime_dataset_root}'/lfw.bin' ]
    then
        Info 'face recognition dataset exits'
        return 0
    else
        Warr "pls download dataset from ${source_file} and put to ./datasets/face_recognition/"
        return 1
    fi
}

# 默认的 batch_list
default_batch_list=(1 4)

# 1. load config file
while [[ $# -gt 0 ]]; do
    if [ "$1" = "-f" ]; then
        file_conf=$2
        shift 2
    elif [ "$1" = "-b" ]; then
        shift
        batch_list=()
        while [[ $1 != -* && ! -z $1 ]]; do
            batch_list+=($1)
            shift
        done
    else
        echo "Invalid option: $1"
        exit 1
    fi
done

# 如果 batch_list 数组为空，则使用默认值
if [ ${#batch_list[@]} -eq 0 ]; then
    batch_list=("${default_batch_list[@]}")
fi
source $file_conf

echo "Batch list: ${batch_list[@]}"

# 2. check config and evn
check_model $model_url
check_dataset $dataset_url
have_dataset=$?

for batch_size in ${batch_list[@]};
do
    # 3. build model
    Build_model $runtime_model_path

    # 4. model compare
    Run_compare $runtime_model_path

    # 5. model val
    if [[ ${have_dataset} -ne 0 ]]
    then
        Warr "NO dataset, skip model val"
    else
        Run_val $runtime_model_path $runtime_dataset_root
    fi

    # 5. perf model
    Run_perf
done
