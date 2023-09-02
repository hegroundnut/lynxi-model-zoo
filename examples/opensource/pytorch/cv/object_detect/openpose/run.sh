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
                                --imgsz 184 368  \
                                --mean 128 \
                                --variance 256 \
                                --output_type float32
    if [ $? -ne 0 ]
    then
        msg="${model} without quant failed"
        Error $msg
        exit 1
    else
        msg="${model} without quant success"
        Info $msg
    fi

    quant_images_path=${PROJECT_ROOT}/dataset/COCO/quant_image/

    if [ -d ${quant_images_path} ]; then
        count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
        if [ $count -gt 0 ]; then
            msg="start do model: ${model} with quant"
            Info $msg
            python3 lynxi_model_build.py --model ${model} \
                                        --imgsz 184 368  \
                                        --mean 128 \
                                        --variance 256 \
                                        --quant \
                                        --quant_images ${quant_images_path} \
                                        --output_type float32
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
                            --torchmodel $torch_model   \
                            --mean 128 \
                            --variance 256 \
                            --imgsz 184 368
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
        python3 val.py --model ${name} \
                       --imgsz 184 368
        if [ $? -ne 0 ]
        then
            msg="${name} run openpose body val failed"
            Error $msg
            exit 1
        else
            msg="${name} run openpose body val success"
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
        /usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
    done
}

# 0. default config
runtime_dataset_root='./datasets/coco'
runtime_model_path='./weights/body_pose_model.pt'
runtime_code_path='./pytorch-openpose'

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
        Info 'coco dataset exist'
        return 0
    else
        Warr "pls download dataset from ${source_file} and put to ./datasets/"
        return 1
    fi
}

function check_code() {
    source_file=$1
    if [ -d ${runtime_code_path} ]
    then
        Info 'start to prepare code'
        cd ${runtime_code_path}
        # 切换到指定版本
        git checkout 5ee71dc10020403dc3def2bb68f9b77c40337ae2
        # 安装python依赖
        pip3 install -r requirements.txt
        if [ $? -ne 0 ];
        then
            echo "[ERROE] requirements install failed"
            exit 1
        fi
        cd ..
    else
        Warr "pls download pytorch openpose code from ${source_file} and retry"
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
    Error 'pytorch openpose code check failed'
fi

# 3. build model
Build_model $runtime_model_path

# 4. model compare
Run_compare $runtime_model_path

runtime_model_path=${runtime_model_path/%pt/torchscript}
# 5. model val
if [[ ${have_dataset} -ne 0 ]]
then
    Warr "NO dataset, skip model val"
else
    Run_val $runtime_model_path
fi

# 6. perf model
Run_perf
