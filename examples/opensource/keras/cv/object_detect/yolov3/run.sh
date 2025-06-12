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
                                 --input_nodes input_1 \
                                 --imgsz 416 416    \
                                 --batch_size ${batch_size}  \
                                 --mean 0   \
                                 --variance 255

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
                                        --input_nodes input_1 \
                                        --imgsz 416 416    \
                                        --batch_size ${batch_size}  \
                                        --mean 0   \
                                        --variance 255   \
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
    keras_model=$1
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
        python3 lyncompare.py --darknet-model ${keras_model} \
                              --apu-model ${name}   \
                              --imgsz 416 416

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

# function Run_val() {
#     keras_model=$1
#     dataset_dir=$2
#     if [ -n $SKIP_FRAMEWORK_VAL ] && [[ $SKIP_FRAMEWORK_VAL -ne 0 ]]
#     then
#         msg="skip framework val"
#         Info $msg
#         model_list=()
#     else
#         model_list=(${keras_model})
#     fi
#     # 自动获取当前lyngor版本编译生成物
#     model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

#     model_names=$(ls ${model_path} | grep "_b${batch_size}")

#     for name in ${model_names}
#     do
#         model=${model_path}'/'${name}'/Net_0'
#         model_list+=($model)
#     done

#     for name in ${model_list[@]}
#     do
#         msg="start to val: ${name}"
#         Info $msg
#         python3 val.py --model ${name} --dataset ${dataset_dir}

#         if [ $? -ne 0 ]
#         then
#             msg="${name} model val failed"
#             Error $msg
#             exit 1
#         else
#             msg="${name} model val success"
#             Info $msg
#         fi
#     done
# }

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
runtime_dataset_root='./datasets/coco/'
# runtime_model_path='./weights/yolov3.weights'
# runtime_save_path='./weights/yolov3.h5'          # 权重转为keras模型图
runtime_code_path='./keras-yolo3/'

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
        if [[ $commit_msg =~ (Added command line option parsing) ]]
        then
            Info 'keras-yolov3 code done'
        else
            git checkout e6598d13c703029b2686bc2eb8d5c09badf42992

            # 安装python依赖
            pip3 install Keras==2.2.5 tensorflow==1.15.0
            if [ $? -ne 0 ];
            then
                echo "[ERROE] requirements install failed"
                exit 1
            fi
        fi
        cd ..
    else
        Warr "pls download PaddleDetection code from ${source_file} and retry"
        exit 1
    fi
}

function check_dataset() {
    source_file=$1
    if [ -f ${runtime_dataset_root}'/val2017.txt' ]
    then
        Info 'coco2017 dataset exits'
        return 0
    else
        Warr "pls download dataset from ${source_file} and put to ./datasets/"
        return 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("yolov3")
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
    Error 'keras-yolov3 code check failed'
fi

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["yolov3"]="./weights/yolov3.weights"

for net_name in "${model_list[@]}";
do
    Info "start to do ${net_name}"
    runtime_model_path=${model_list_dict[$net_name]}

    check_model $model_url

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path

        runtime_save_path="${runtime_model_path/.weights/.h5}"
        # 4. model compare
        Run_compare $runtime_save_path

        # 5. perf model
        Run_perf
    done
done
