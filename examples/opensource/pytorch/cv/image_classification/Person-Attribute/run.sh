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
                                 --mean 123.68 116.28 103.5 \
                                 --variance 58.395 57.12 57.375  \
                                 --batch_size ${batch_size} \
                                 --imgsz 288 144    \
                                 --dataset market   \
                                 --backbone resnet50

    if [ $? -ne 0 ]
    then
        msg="${model} without quant failed"
        Error $msg
        exit 1
    else
        msg="${model} without quant success"
        Info $msg
    fi

    quant_images_path=${PROJECT_ROOT}/dataset/Reid/quant_image/

    if [ -d ${quant_images_path} ]; then
        count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
        if [ $count -gt 0 ]; then
            msg="start do model: ${model} with quant"
            Info $msg
            python3 lynxi_model_build.py --model ${model} \
                                        --mean 123.68 116.28 103.5 \
                                        --variance 58.395 57.12 57.375  \
                                        --batch_size ${batch_size} \
                                        --imgsz 288 144    \
                                        --dataset market   \
                                        --backbone resnet50    \
                                        --quant \
                                        --quant_images ${quant_images_path} \
                                        --quant_wscale power2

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
                             --weight $torch_model  \
                             --device 0 \
                             --mean 123.68 116.28 103.5 \
                             --variance 58.395 57.12 57.375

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
    runtime_dataset=$2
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
        python3 evaluation.py --data-path $runtime_dataset \
                              --weight ${name}

        if [ $? -ne 0 ]
        then
            msg="${name} run Market-1501 val failed"
            Error $msg
            exit 1
        else
            msg="${name} run Market-1501 val success"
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
runtime_model_path='./weights/resnet50_nfc_market.pth'
runtime_code_path='./Person-Attribute-Recognition-MarketDuke/'

function check_dataset() {
    source_file=$1
    if [ -d ${runtime_dataset_root}'/Market-1501/attribute' ]
    then
        Info 'Market-1501 dataset exits'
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
        commit_msg=$(git log -1 --pretty=%B | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
        if [[ $commit_msg == "add market-1501 valdataloader for test" ]]
        then
            Info 'Person-Attribute-Recognition-MarketDuke code done'
        else
            git checkout 79c0438735a1fe39936bf952f548855a0a38fe55
            # 修改代码
            # 查询patch状态
            git apply --stat  ../patch/0001-add-market-1501-valdataloader-for-test.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check commitid"
                exit 1
            fi
            # 检查patch是否能正常合入（无提示则正常）
            git apply --check ../patch/0001-add-market-1501-valdataloader-for-test.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check patch"
                exit 1
            fi
            # 打入patch
            git am ../patch/0001-add-market-1501-valdataloader-for-test.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch apply failed, pls check branch"
                exit 1
            fi
        fi
        cd ..
    else
        Warr "pls download Person-Attribute-Recognition-MarketDuke code from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("resnet50_nfc_market")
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

check_code $code_url
if [ $? -ne 0 ]
then
    Error 'Person-Attribute-Recognition-MarketDuke code check failed'
fi

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["resnet50_nfc_market"]="./weights/resnet50_nfc_market.pth"

for model_name in "${model_list[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}

    check_model $model_url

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
            if [ $have_dataset -ne 0 ]
            then
                Warr 'dataset not exit, so skip model eva'
            else
                Run_val $runtime_model_path $runtime_dataset_root
            fi
        fi

        # 6. perf model
        Run_perf
    done
done
