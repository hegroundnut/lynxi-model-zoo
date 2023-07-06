#!/bin/bash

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
    batch_size=$2
    msg="start do model: ${model} without quant"
    Info $msg
    python3 apu_build.py --model $model \
                         --max_seq_length 128 \
                         --batch_size $batch_size

    if [ $? -ne 0 ]
    then
        msg="${model} without quant failed"
        Error $msg
        exit 1
    else
        msg="${model} without quant success"
        Info $msg
    fi
}

function Run_val() {
    torch_model=$1
    batch_size=$2

    if [ -n $SKIP_FRAMEWORK_VAL ] && [[ $SKIP_FRAMEWORK_VAL -ne 0 ]]
    then
        msg="skip framework val"
        Info $msg
        model_list=()
    else
        model_list=(${torch_model}) 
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
        python3 lynxi_val.py --dataset_path  ${runtime_dataset_path} \
                             --model ${name}\
                             --batch_size $batch_size

        if [ $? -ne 0 ]
        then
            msg="${name} run val failed"
            Error $msg
            exit 1
        else
            msg="${name} run val success"
            Info $msg
        fi
    done
}


function Run_compare() {
    torch_model=$1
    batch_size=$2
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
        python3 model_compare.py --lyngor_model_path $name \
                                 --torch_model_path $torch_model \
                                 --batch_size $batch_size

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
#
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
        /usr/local/lynxi/sdk/tests/inferPerf $name 1000
    done
}

# 0. default config
runtime_dataset_path='./datasets/cnews.val.txt'
runtime_model_path='./weights/bert_chinese_classification.pth'
batch_size=4

function check_dataset() {
    source_file=$1
    if [ -f $runtime_dataset_path ]
    then
        Info $runtime_dataset_path' exits'
        return 0
    else
        Warr "pls download dataset from ${source_file}  and put to ./datasets/"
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

check_model $runtime_model_path

# 3. build model
Build_model $runtime_model_path $batch_size

# 4. model compare
Run_compare $runtime_model_path $batch_size

# 5. model eva
if [ $have_dataset -ne 0 ]
then
    Warr 'dataset not exit, so skip model eva'
else
    Run_val $runtime_model_path $batch_size
fi

# 6. perf model
Run_perf
