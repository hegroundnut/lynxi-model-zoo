#!/bin/bash

SAMPLE_ROOT=${PWD}
PROJECT_ROOT=${SAMPLE_ROOT}'/../../../../../../'
echo $PROJECT_ROOT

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
                                 --model_type ONNX \
                                 --imgsz 736 1280 \
                                 --mean 109.125 102.6 91.35 \
                                 --variance 51.525 50.4 50.625 \
                                 --input_nodes x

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
    onnx_model=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path})

    for name in ${model_names}
    do
        if [[ $name =~ 'det' ]]
        then
            model=${model_path}'/'${name}'/Net_0'
            model_list+=($model)
        fi
    done

    for name in ${model_list[@]}
    do
        msg="start to compare: ${name}"
        Info $msg
        python3 model_compare.py --model $name \
                                 --onnxmodel $onnx_model \
                                 --mean 109.125 102.6 91.35 \
                                 --variance 51.525 50.4 50.625  \
                                 --imgsz 736 1280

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
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path})

    for name in ${model_names}
    do
        if [[ $name =~ 'det' ]]
        then
            model=${model_path}'/'${name}'/Net_0'
            model_list+=($model)
        fi
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 lynxi_val.py -c PaddleOCR/configs/det/det_mv3_db.yml \
                             -o Global.model_path=${name} \
                                Global.mean=0.485,0.456,0.406 \
                                Global.std=0.229,0.224,0.225 \
                                PostProcess.box_thresh=0.5 \
                                PostProcess.unclip_ratio=1.5 \
                                Eval.dataset.data_dir=${runtime_dataset_root} \
                                Eval.dataset.label_file_list=${runtime_dataset_root}'/test_icdar2015_label.txt'
        if [ $? -ne 0 ]
        then
            msg="${name} run text_localization val failed"
            Error $msg
            exit 1
        else
            msg="${name} run text_localization val success"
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
        if [[ $name =~ 'det' ]]
        then
            model=${model_path}'/'${name}'/Net_0'
            model_list+=($model)
        fi
    done

    for name in ${model_list[@]}
    do
        msg="${name} start to perf:"
        Info $msg
        /usr/local/lynxi/sdk/tests/inferPerfv2 $name 1000
    done
}

# 0. default config
runtime_dataset_root='./datasets/text_localization'
runtime_model_path='./weights/paddleOCRv3_det.onnx'
runtime_code_path='./PaddleOCR'

function check_dataset() {
    source_file=$1
    if [ -f ${runtime_dataset_root}'/ch4_test_images/img_1.jpg' ]
    then
        Info 'text_localization dataset exits'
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

        # check commit
        commit_msg=$(git log -1 --pretty=%B);
        if [ "$commit_msg" == 'ocr patch v2' ]
        then
            Info 'PaddleOCR code done'
        else
            git checkout 15d7ef576561ffa7330ea639324e784f5bc43590
            # 修改代码
            # 查询patch状态
            git apply --stat  ../patch/0001-ocr-patch-v2.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check commitid"
                exit 1
            fi
            # 检查patch是否能正常合入（无提示则正常）
            git apply --check ../patch/0001-ocr-patch-v2.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check patch"
                exit 1
            fi
            # 打入patch
            git am ../patch/0001-ocr-patch-v2.patch --ignore-whitespace

            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch apply failed, pls check branch"
                exit 1
            fi
        fi        
        cd ..
    else
        Warr "pls download PaddleOCR code from ${source_file} and retry"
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
    Error 'PaddleOCR code check failed'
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
