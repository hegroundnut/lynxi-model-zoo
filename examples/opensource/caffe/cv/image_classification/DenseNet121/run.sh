#!/bin/bash

SAMPLE_ROOT=${PWD}
PROJECT_ROOT=${PWD}/../../../../../../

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
    prototxt_path=$2
    msg="start do model: ${model} without quant: "
    Info $msg
    python3 ${PROJECT_ROOT}/python/lynxi_model_compile.py \
            --model ${prototxt_path} \
            --weight ${model} \
            --batch_size ${batch_size}  \
            --mean 103.939 116.779 123.686 \
            --variance 58.82353  \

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
            python3 ${PROJECT_ROOT}/python/lynxi_model_compile.py \
                --model ${prototxt_path} \
                --weight ${model}  \
                --batch_size ${batch_size}  \
                --mean 103.939 116.779 123.686 \
                --variance 58.82353  \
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
    caffe_model=$1
    caffe_prototxt=$2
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
        msg="start to compare: ${name}"
        Info $msg
        python3 model_compare.py --model $name \
                             --prototxt $caffe_prototxt \
                             --weight $caffe_model  \
                             --device 0 \
                             --mean 103.939 116.779 123.686 \
                             --variance 58.82353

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
    if [ -n $SKIP_FRAMEWORK_VAL ] && [[ $SKIP_FRAMEWORK_VAL -ne 0 ]]
    then
        msg="skip framework val"
        Info $msg
    else
        msg="start to val: caffe model"
        Info $msg
        python3 val.py --model ${runtime_prototxt_orl_path} \
                --weight ${runtime_model_path} \
                --dataset_root "${runtime_dataset_root}ilsvrc2012/ILSVRC2012_val/" \
                --mean 103.939 116.779 123.686 \
                --variance 58.82353
    fi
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
        python3 val.py --model ${name} \
                  --dataset_root "${runtime_dataset_root}ilsvrc2012/ILSVRC2012_val/"

        if [ $? -ne 0 ]
        then
            msg="${name} run ILSVRC2012_val failed"
            Error $msg
            exit 1
        else
            msg="${name} run ILSVRC2012_val success"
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
runtime_dataset_root='./datasets/'
runtime_model_path='./weights/DenseNet_121.caffemodel'
runtime_prototxt_path='./weights/DenseNet_121.prototxt'
runtime_prototxt_orl_path='./weights/DenseNet_121_orl.prototxt'

function check_dataset() {
    source_file=$1
    if [ -f "${runtime_dataset_root}ilsvrc2012/ILSVRC2012_val/ILSVRC2012_val_00000001.JPEG" ]
    then
        Info 'ILSVRC dataset exits'
        return 0
    else
        Warr "pls download dataset from ${source_file} and create a soft connection refer to README.md"
        return 1
    fi
}

function check_model() {
    source_file=$1
    if [ -f "${runtime_model_path}" ]
    then
        Info "${runtime_model_path} exits"
    else
        Error "pls download ${source_file} and put to ./weights/"
        exit 1
    fi
}

function check_prototxt() {
    source_file=$1
    if [ -f ${runtime_prototxt_path} ]
    then
        Info "${runtime_prototxt_path} exits"
    else
        Error "pls download ${source_file} and put to ./weights/ and rewrite it refer to README.md"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("DenseNet_121")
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
check_dataset $dataset_url
have_dataset=$?

check_model $model_url

check_prototxt $prototxt_url

for batch_size in ${batch_list[@]};
do
    # 3. build model
    Build_model $runtime_model_path $runtime_prototxt_path

    # 4. model compare

    Run_compare $runtime_model_path $runtime_prototxt_orl_path

    if [ -n $TEST_GOLDEN ] && [[ $TEST_GOLDEN -eq 1 ]]
    then
        Info "Test Golden mode, skip val"
    else
        # 5. model eva
        if [ $have_dataset -ne 0 ]
        then
            Warr 'dataset not exit, so skip model eva'
        else
            Run_val
        fi
    fi

    # 6. perf model
    Run_perf
done
