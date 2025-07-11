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
                                 --arch ${arch} \
                                 --batch_size ${batch_size} \
                                 --imgsz ${imgsz} ${imgsz}  \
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

    # quant_images_path=${PROJECT_ROOT}/dataset/ilsvrc2012/quant_image/

    # if [ -d ${quant_images_path} ]; then
    #     count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
    #     if [ $count -gt 0 ]; then
    #         msg="start do model: ${model} with quant"
    #         Info $msg
    #         python3 lynxi_model_build.py --model ${model} \
    #                                     --arch ${arch}  \
    #                                     --batch_size ${batch_size} \
    #                                     --imgsz ${imgsz} ${imgsz}  \
    #                                     --mean 123.675 116.28 103.53 \
    #                                     --variance 58.395 57.12 57.375  \
    #                                     --quant \
    #                                     --quant_images ${quant_images_path}

    #         if [ $? -ne 0 ]
    #         then
    #             msg="${model} with quant failed"
    #             Error $msg
    #             exit 1
    #         else
    #             msg="${model} with quant success"
    #             Info $msg
    #         fi
    #     else
    #         msg="quant image is none, So skip build quant model."
    #         Warr $msg
    #         msg="if you want to build quant model, pls put images to"${quant_images_path}
    #         Warr $msg
    #     fi
    # else
    #     msg="quant image is none, So skip build quant model."
    #     Warr $msg
    #     msg="if you want to build quant model, pls put images to"${quant_images_path}
    #     Warr $msg
    # fi

}

function Run_compare() {
    torch_model=$1
    arch=$2
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "${arch}_pytorch_b${batch_size}")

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
                             --imgsz ${imgsz}   \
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
    arch=$2
    dataset_dir=$3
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

    model_names=$(ls ${model_path} | grep "${arch}_pytorch_b${batch_size}")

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
                       --imgsz ${imgsz}   \
                       --mean 123.675 116.28 103.53 \
                       --variance 58.395 57.12 57.375    \
                       --dataset_root ${dataset_dir}

        if [ $? -ne 0 ]
        then
            msg="${name} model val failed"
            Error $msg
            exit 1
        else
            msg="${name} model val success"
            Info $msg
        fi
    done
}

function Run_perf() {
    arch=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "${arch}_pytorch_b${batch_size}")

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
runtime_dataset_root='./datasets/ilsvrc2012/ILSVRC2012_val/'
runtime_code_path='./deit'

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
    if [ -f ${runtime_dataset_root}'/ILSVRC2012_val_00000001.JPEG' ]
    then
        Info 'ILSVRC2012 dataset exits'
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

        # check commit
        commit_msg=$(git log -1 --pretty=%B | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
        if [[ $commit_msg =~ "Merge pull request #229 from bhheo/main" ]]
        then
            Info 'deit code done'
        else
            git checkout 263a3fcafc2bf17885a4af62e6030552f346dc71
            # 安装python依赖
            pip3 install -r timm
            if [ $? -ne 0 ];
            then
                echo "[ERROE] requirements install failed"
                exit 1
            fi
        fi

        cd ..
    else
        Warr "pls download deit code from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("deit_tiny_patch16_224" "deit_small_patch16_224" "deit_base_patch16_224"
            "deit_tiny_distilled_patch16_224" "deit_small_distilled_patch16_224" "deit_base_distilled_patch16_224")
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
    Error 'deit code check failed'
fi

declare -A model_list_dict
model_list_dict["deit_tiny_patch16_224"]="./weights/deit_tiny_patch16_224.pth"
model_list_dict["deit_small_patch16_224"]="./weights/deit_small_patch16_224.pth"
model_list_dict["deit_base_patch16_224"]="./weights/deit_base_patch16_224.pth"
model_list_dict["deit_tiny_distilled_patch16_224"]="./weights/deit_tiny_distilled_patch16_224.pth"
model_list_dict["deit_small_distilled_patch16_224"]="./weights/deit_small_distilled_patch16_224.pth"
model_list_dict["deit_base_distilled_patch16_224"]="./weights/deit_base_distilled_patch16_224.pth"
# model_list_dict["deit_base_patch16_384"]="./weights/deit_base_patch16_384.pth"
# model_list_dict["deit_base_distilled_patch16_384"]="./weights/deit_base_distilled_patch16_384.pth"

for arch in "${model_list[@]}";
do
    echo ${arch}
    runtime_model_path=${model_list_dict[${arch}]}
    check_model $runtime_model_path

    imgsz=$(echo $arch | sed 's/.*_\([0-9]\+\).*/\1/')

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path $arch

        # 4. model compare
        Run_compare $runtime_model_path $arch

        if [ -n $TEST_GOLDEN ] && [[ $TEST_GOLDEN -eq 1 ]]
        then
            Info "Test Golden mode, skip val"
        else
            # 5. model val
            if [[ ${have_dataset} -ne 0 ]]
            then
                Warr "NO dataset, skip model val"
            else
                Run_val $runtime_model_path $arch $runtime_dataset_root
            fi
        fi

        # 6. perf model
        Run_perf $arch
    done
done