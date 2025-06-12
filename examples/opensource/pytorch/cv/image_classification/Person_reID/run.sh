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
    config=$2

    msg="start do model: ${model} without quant"
    Info $msg    
    python3 lynxi_model_build.py --model_path ${model} \
                                 --config_path ${config} \
                                 --batch_size ${batch_size} \
                                 --input_nodes x \
                                 --imgsz 256 128 \
                                 --mean 123.675 116.28 103.53 \
                                 --variance 58.395 57.12 57.375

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
    config=$2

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
                                 --model_path ${torch_model} \
                                 --config_path ${config} \
                                 --mean 123.675 116.28 103.53 \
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
    dataset_dir=$2
    config=$3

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
        python3 val.py --model_path ${name}  \
                       --test_dir ${dataset_dir} \
                       --batchsize ${batch_size} \
                       --config_path ${config}

        if [ $? -ne 0 ]
        then
            msg="${name} model val failed"
            Error $msg
            exit 1
        else
            python3 Person_reID_baseline_pytorch/evaluate.py
            msg="${name} model val success"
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
runtime_dataset_root='./datasets/Market/pytorch'
runtime_model_path='./weights/model/ft_ResNet50/ft_ResNet50_last.pth'
runtime_model_config_path='./weights/model/ft_ResNet50/opts.yaml'
runtime_code_path='./Person_reID_baseline_pytorch'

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

function check_dataset() {
    source_file=$1
    if [ -f ${runtime_dataset_root}'/query/0001/0001_c1s1_001051_00.jpg' ]
    then
        Info 'Market dataset exits and prepare done'
        return 0
    else
        tmp_dataset_root=${runtime_dataset_root%/*}
        if [ -f ${tmp_dataset_root}'/query/0001_c1s1_001051_00.jpg' ]
        then
            Info 'Market dataset exits, start to prepare dataset'
            python3 Person_reID_baseline_pytorch/prepare.py --dataset_path ${tmp_dataset_root}
            Info 'prepare dataset done'
            return 0
        else
            Warr "pls download dataset from ${source_file} and put to ./datasets/ and execute prepare.py"
            return 1
        fi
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
        if [ "$commit_msg" == 'add args' ]
        then
            Info 'Person_reID_baseline_pytorch code done'
        else
            git checkout 20153488c1048ae01ebb30f18022d372a939a8c7
            # 修改代码
            # 查询patch状态
            git apply --stat  ../patch/0001-add-args.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check commitid"
                exit 1
            fi
            # 检查patch是否能正常合入（无提示则正常）
            git apply --check ../patch/0001-add-args.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check patch"
                exit 1
            fi
            # 打入patch
            git am ../patch/0001-add-args.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch apply failed, pls check branch"
                exit 1
            fi

            # 安装python依赖
            pip3 install pretrainedmodels "timm>=0.6.0"
            if [ $? -ne 0 ];
            then
                echo "[ERROE] requirements install failed"
                exit 1
            fi
        fi
        cd ..
    else
        Warr "pls download Person_reID_baseline_pytorch code from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("ft_ResNet50")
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

# 存储多个模型信息
declare -A model_list_dict
model_list_dict["ft_ResNet50"]="./weights/model/ft_ResNet50/ft_ResNet50_last.pth"

for model_name in "${model_list[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}
    check_model $model_url

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path $runtime_model_config_path

        # 4. model compare
        Run_compare $runtime_model_path $runtime_model_config_path

        if [ -n $TEST_GOLDEN ] && [[ $TEST_GOLDEN -eq 1 ]]
        then
            Info "Test Golden mode, skip val"
        else
            # 5. model val
            if [[ ${have_dataset} -ne 0 ]]
            then
                Warr "NO dataset, skip model val"
            else
                Run_val $runtime_model_path $runtime_dataset_root $runtime_model_config_path
            fi
        fi

        # 6. perf model
        Run_perf
    done
done
