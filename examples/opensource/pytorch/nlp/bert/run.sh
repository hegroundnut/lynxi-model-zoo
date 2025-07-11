#!/bin/bash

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
    python3 apu_build.py --model $model \
                         --max_seq_length 128   \
                         --batch_size ${batch_size}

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
    torch_model=$1
    max_tokens_index=$2
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "${model_name}_apu_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done    

    for name in ${model_list[@]}
    do
        msg="start to compare: ${name}"
        Info $max_seq_length
        python3 model_compare.py --lyngor_model_path $name \
                                 --torch_model_path $torch_model \
                                 --max_seq_length 128 \
                                 --batch_size ${batch_size} \
                                 --max_token_index $max_tokens_index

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
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "${model_name}_apu_b${batch_size}")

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

function check_model() {
    source_file=$1
    if [ -e ${runtime_model_path} ]
    then
        Info "${runtime_model_path} exits"
    else
        Error "pls download ${source_file} and put to ./weights/"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("bert-tiny" "bert-base-uncased"
            "bert-large-uncased" "bert-base-chinese")
file_conf="./config/user.conf"

function print_help()
{
    echo "================================================="
    echo "$0 -b 1,4,7 -m modelname -f config.conf"
    echo "-b batch_list(1,2,4)"
    echo "-m model"
    echo "-f config.conf"
    echo "-h print_help"
    echo "================================================="
}

while getopts "f:b:hm:" arg    #选项后面的冒号表示该选项需要参数
do
    case $arg in
        b)
            batch_list_orig=$OPTARG
            IFS=',' read -ra batch_list <<< "$batch_list_orig"
            ;;
        m)
            model_list_orig=$OPTARG
            IFS=',' read -ra model_list <<< "$model_list_orig"
            ;;
        f)
            file_conf="$OPTARG"
            ;;
        h)
            print_help
            exit 0
            ;;
        ?)  #当有不认识的选项的时候arg为?
            echo "unkonw argument"
            print_help
            exit 2
            ;;
    esac
done

source $file_conf

echo "Batch list: ${batch_list[@]}"
echo "Model list: ${model_list[@]}"

# 存储多个模型信息
declare -A model_list_dict
model_list_dict["bert-tiny"]="./weights/bert-tiny"
model_list_dict["bert-base-uncased"]="./weights/bert-base-uncased"
model_list_dict["bert-large-uncased"]="./weights/bert-large-uncased"
model_list_dict["bert-base-chinese"]="./weights/bert-base-chinese"

for model_name in "${model_list[@]}";
do

    Info "start to do ${model_name}"
    
    # 0. default config
    runtime_model_path=${model_list_dict[$model_name]}

    # 1. check config and evn
    check_model $runtime_model_path

    for batch_size in ${batch_list[@]};
    do
        # 2. build model
        Build_model $runtime_model_path

        # 3. model compare
        max_tokens_index=$(cat $runtime_model_path/vocab.txt | wc -l)
        Run_compare $runtime_model_path $max_tokens_index

        # 4. perf model
        Run_perf
    done
done
