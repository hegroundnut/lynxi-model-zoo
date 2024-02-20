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
                                 --input_nodes data \
                                 --batch_size ${batch_size} \
                                 --imgsz 96 96

    if [ $? -ne 0 ]
    then
        msg="${model} without quant failed"
        Error $msg
        exit 1
    else
        msg="${model} without quant success"
        Info $msg
    fi

    msg="There do not have dataset, so skip build quant model"
    Info $msg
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
                              --apu-model ${name}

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
        /usr/local/lynxi/sdk/tests/inferPerf $name 10000
    done
}

# 0. default config
runtime_dataset_root=''
runtime_model_path='./weights/genderage.onnx'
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

# 默认的 batch_list
default_batch_list=(1)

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

for batch_size in ${batch_list[@]};
do
    # 3. build model
    Build_model $runtime_model_path

    # 4. model compare

    Run_compare $runtime_model_path

    # 5. perf model
    Run_perf
done
