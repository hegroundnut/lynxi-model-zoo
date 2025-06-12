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
    arch=$2
    msg="start do model: ${model} without quant"
    Info $msg
    python3 lynxi_model_build.py --model ${model} \
                                 --imgsz 256 256  \
                                 --input_type uint8 \
                                 --batch_size ${batch_size}
}

function Run_compare() {
    torch_model=$1
    arch=$2
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')
    
    model_names=$(ls ${model_path} | grep "${arch}_b${batch_size}")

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
                                 --imgsz 256 256
    done
}

function Run_perf() {
    arch=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "${arch}_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="${name} start to perf:"
        Info $msg
        /usr/local/lynxi/sdk/tests/inferPerfv2 $name 100
    done
}

# 0. default config
runtime_code_path='./Real-ESRGAN'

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

        # check tag
        commit_msg=$(git log -1 --pretty=%B);
        if [ "$commit_msg" == 'add github release workflow, v0.3.0' ]
        then
            Info 'Real-ESRGAN code done'
        else
            git checkout v0.3.0

            pip3 install "basicsr>=1.4.2"
            if [ $? -ne 0 ];
            then
                echo "[ERROE] pip3 install error"
                exit 1
            fi
        fi
        cd ..
    else
        Warr "pls download Real-ESRGAN code from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("x4plus_anime_6B")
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

# 2. check config and evn
check_code $code_url
if [ $? -ne 0 ]
then
    Error 'Real-ESRGAN code check failed'
fi


declare -A model_list_dict
model_list_dict["x4plus_anime_6B"]="./weights/RealESRGAN_x4plus_anime_6B.pth"

for arch in "${model_list[@]}";
do
    runtime_model_path=${model_list_dict[${arch}]}
    check_model $runtime_model_path

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path $arch

        # 4. model compare
        Run_compare $runtime_model_path $arch

        # 5. perf model
        Run_perf $arch
    done
done