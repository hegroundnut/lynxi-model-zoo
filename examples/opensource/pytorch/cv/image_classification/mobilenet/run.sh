#!/bin/bash

SAMPLE_ROOT=${PWD}
PROJECT_ROOT=${SAMPLE_ROOT}'/../../../../../../'

# Log functions
function Error() {
    msg=${*:1}
    timestamp=$(date +"%Y-%m-%d %H:%M:%S")
    echo -e "\e[31m[ERROR] ${timestamp} ${msg} \e[0m"
}

function Info() {
    msg=${*:1}
    timestamp=$(date +"%Y-%m-%d %H:%M:%S")
    echo -e "\e[32m[INFO]${timestamp} ${msg} \e[0m"
}

function Warr() {
    msg=${*:1}
    timestamp=$(date +"%Y-%m-%d %H:%M:%S")
    echo -e "\e[33m[Warrning] ${timestamp} ${msg} \e[0m"
}


# compile model
function Build_model() {
    model=$1

    msg="start do model: ${model} without quant"
    Info $msg
    python3 lynxi_model_build.py --model ${model} \
                                --imgsz 32 32  \
                                --mean 0.5070751592371323 0.48654887331495095 0.4409178433670343 \
                                --variance 0.2673342858792401 0.2564384629170883 0.27615047132568404 \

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

function Run_compare() {
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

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
        python3 model_compare.py --model $name \
                            --mean 0.5070751592371323 0.48654887331495095 0.4409178433670343 \
                            --variance 0.2673342858792401 0.2564384629170883 0.27615047132568404 \
                            --imgsz 32 32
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
        python3 val.py --model_path ${name} \
                       --weights ${runtime_model_path}  
        if [ $? -ne 0 ]
        then
            msg="${name} run mobilenet body val failed"
            Error $msg
            exit 1
        else
            msg="${name} run mobilenet body val success"
            Info $msg
        fi

    done
}

function Run_perf() {
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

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
        /usr/local/lynxi/sdk/tests/inferPerfv2 $name 100000
    done
}

# 0. default config
runtime_dataset_root='./pytorch-cifar100/data/cifar-100-python'
runtime_model_path='./weights/mobilenetv1-cifar100.pth'
runtime_code_path='./pytorch-cifar100'

function check_model() {
    source_file=$1
    if [ -f ${runtime_model_path} ]
    then
        Info "${runtime_model_path} exist"
    else
        Error "pls download ${source_file} and put to ./weights/"
        exit 1
    fi
}

function check_dataset() {
    source_file=$1
    if [ -d ${runtime_dataset_root} ]
    then
        Info 'cifar100 dataset exist'
        return 0
    else
        Warr "pls download dataset from ${source_file} and put to ./pytorch-cifar100/data/"
        return 1
    fi
}

function check_code() {
    source_file=$1
    if [ -d ${runtime_code_path} ]
    then
        Info 'start to prepare code'
        cd ${runtime_code_path}
        echo ${runtime_code_path}
        # 切换到指定版本
        git checkout 11d8418f415b261e4ae3cb1ffe20d06ec95b98e4

    else
        Warr "pls download pytorch-cifar100 code from ${source_file} and retry"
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
check_model $model_url
check_dataset $dataset_url
have_dataset=$?

check_code $code_url
if [ $? -ne 0 ]
then
    Error 'pytorch-cifar100 code check failed'
fi

# 3. build model
Build_model $runtime_model_path
sleep 5

# 4. model compare
Run_compare $runtime_model_path

runtime_model_path=${runtime_model_path/%pt/torchscript}
sleep 5 

# 5. model val
if [[ ${have_dataset} -ne 0 ]]
then
    Warr "NO dataset, skip model val"
else
    Run_val $runtime_model_path
fi

# 6. perf model
Run_perf
