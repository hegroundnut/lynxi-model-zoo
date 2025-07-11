#!/bin/bash

SAMPLE_ROOT=${PWD}
PROJECT_ROOT=${SAMPLE_ROOT}'/../../../../../../'
echo $PROJECT_ROOT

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
                                 --model_type ONNX \
                                 --imgsz "${model_shape[@]}" \
                                 --batch_size ${batch_size} \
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

    model_names=$(ls ${model_path} | grep "_b${batch_size}_h${model_shape[0]}_w${model_shape[1]}")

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
                                 --imgsz "${model_shape[@]}"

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

    model_names=$(ls ${model_path} | grep "_b${batch_size}_h${model_shape[0]}_w${model_shape[1]}")

    h=$(awk -v val="${model_shape[0]}" 'BEGIN {print val}')
    w=$(awk -v val="${model_shape[1]}" 'BEGIN {print val}')

    # 根据新的输入维度生成新的配置文件
    new_config_yml="det_mv3_db.yml"
    sed "s/image_shape: \[736, 1280\]/image_shape: \[${h}, ${w}\]/g" ./PaddleOCR/configs/det/det_mv3_db.yml > ${new_config_yml}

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
        python3 lynxi_val.py -c ${new_config_yml} \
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

    model_names=$(ls ${model_path} | grep "_b${batch_size}_h${model_shape[0]}_w${model_shape[1]}")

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
        /usr/local/lynxi/sdk/tests/inferPerfv2 $name 100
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

# 1. load config
batch_list=(1 4)
model_list=("paddleOCRv3_det" "paddleOCRv3_det_2560"
            "paddleOCRv3_det_960")
file_conf="./config/user_det.conf"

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

check_code $code_url

if [ $? -ne 0 ]
then
    Error 'PaddleOCR code check failed'
fi

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["paddleOCRv3_det"]="./weights/paddleOCRv3_det.onnx"
model_list_dict["paddleOCRv3_det_2560"]="./weights/paddleOCRv3_det.onnx"
model_list_dict["paddleOCRv3_det_960"]="./weights/paddleOCRv3_det.onnx"


for model_name in "${model_list[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}
    check_model $model_url

    if [[ $model_name == "paddleOCRv3_det_2560" ]]; then
        model_shape=(2560 1440)
    elif [[ $model_name == "paddleOCRv3_det_960" ]]; then
        model_shape=(960 960)
    else
        model_shape=(736 1280)
    fi

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path

        # 4. model compare
        Run_compare $runtime_model_path

        if [ -n $TEST_GOLDEN ] && [[ $TEST_GOLDEN -eq 1 ]]
        then
            Info "Test Golden mode, skip val"
        else
            # 5. model eva
            if [[ ${have_dataset} -ne 0 ]]
            then
                Warr 'dataset not exit, so skip model eva'
            else
                Run_val $runtime_model_path
            fi
        fi

        # 6. perf model
        Run_perf
    done
done
