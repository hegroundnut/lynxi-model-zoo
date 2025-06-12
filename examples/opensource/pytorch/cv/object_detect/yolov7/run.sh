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
    # post_model=(0 1)
    post_model=(0)            # lynxi
    model=$1
    input_shape=$2
    for post in ${post_model[@]}
    do
        msg="start do model: ${model} without quant and post: ${post}"
        Info $msg
        python3 lynxi_model_build.py --model ${model} \
                                        --variance 255 \
                                        --batch_size ${batch_size}  \
                                        --imgsz ${input_shape} ${input_shape}   \
                                        --post_mode ${post}

        if [ $? -ne 0 ]
        then
            msg="${model} without quant and post: ${post} failed"
            Error $msg
            exit 1
        else
            msg="${model} without quant and post: ${post} success"
            Info $msg
        fi

        quant_images_path=${PROJECT_ROOT}/dataset/COCO/quant_image/

        if [ -d ${quant_images_path} ]; then
            count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
            if [ $count -gt 0 ]; then
                msg="start do model: ${model} with quant and post: ${post}"
                Info $msg
                python3 lynxi_model_build.py --model ${model} \
                                            --variance 255 \
                                            --batch_size ${batch_size}  \
                                            --imgsz ${input_shape} ${input_shape}   \
                                            --quant \
                                            --quant_images ${quant_images_path} \
                                            --post_mode ${post}

                if [ $? -ne 0 ]
                then
                    msg="${model} with quant and post: ${post} failed"
                    Error $msg
                    exit 1
                else
                    msg="${model} with quant and post: ${post} success"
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
    done

}

function Run_compare() {
    torch_model=$1
    input_shape=$2
    net_name=$3
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    if [[ $net_name == *"yolov7-tiny"* ]]; then
        # 使用 '-' 作为分隔符分割字符串
        IFS='-' read -r model_base model_type model_size <<< "$model_name"

        model_names=$(ls ${model_path} | grep "yolov7-tiny_b${batch_size}_h${model_size}")
    else
        if [[ $net_name == "yolov7-e6e_6" ]]; then
            model_names=$(ls ${model_path} | grep "yolov7-e6e_b${batch_size}")
        else
            model_names=$(ls ${model_path} | grep "${net_name}_b${batch_size}")
        fi
    fi

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        if [[ $name =~ 'x7' ]]
        then
            continue
        else
            msg="start to compare: ${name}"
            Info $msg
            python3 model_compare.py --model $name \
                                    --torchmodel $torch_model  \
                                    --imgsz $input_shape $input_shape   \
                                    --variance 255

            if [ $? -ne 0 ]
            then
                msg="${name} model compare failed"
                Error $msg
                exit 1
            else
                msg="${name} model compare success"
                Info $msg
            fi
        fi
    done
}

function Run_val() {
    torch_model=$1
    input_shape=$2
    net_name=$3
    echo $torch_model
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

    if [[ $net_name == *"yolov7-tiny"* ]]; then
        # 使用 '-' 作为分隔符分割字符串
        IFS='-' read -r model_base model_type model_size <<< "$model_name"

        model_names=$(ls ${model_path} | grep "yolov7-tiny_b${batch_size}_h${model_size}")
    else
        if [[ $net_name == "yolov7-e6e_6" ]]; then
            model_names=$(ls ${model_path} | grep "yolov7-e6e_b${batch_size}")
        else
            model_names=$(ls ${model_path} | grep "${net_name}_b${batch_size}")
        fi
    fi

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 val.py --data ./yolov7/data/coco.yaml \
                            --weights ${name} \
                            --img-size $input_shape    \
                            --batch-size 1 --device cpu

        if [ $? -ne 0 ]
        then
            msg="${name} run coco2017 val failed"
            Error $msg
            exit 1
        else
            msg="${name} run coco2017 val success"
            Info $msg
        fi
    done
}

function Run_perf() {
    net_name=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    if [[ $net_name == *"yolov7-tiny"* ]]; then
        # 使用 '-' 作为分隔符分割字符串
        IFS='-' read -r model_base model_type model_size <<< "$model_name"

        model_names=$(ls ${model_path} | grep "yolov7-tiny_b${batch_size}_h${model_size}")
    else
        if [[ $net_name == "yolov7-e6e_6" ]]; then
            model_names=$(ls ${model_path} | grep "yolov7-e6e_b${batch_size}")
        else
            model_names=$(ls ${model_path} | grep "${net_name}_b${batch_size}")
        fi
    fi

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
runtime_code_path='./yolov7/'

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

function check_model() {
    model_path=$1
    source_file=$2
    if [ -f ${model_path} ]
    then
        Info "${model_path} exits"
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
        if [ "$commit_msg" == 'add_lynxi_compile' ]
        then
            Info 'yolov7 code done'
        else
            git checkout 84932d70fb9e2932d0a70e4a1f02a1d6dd1dd6ca
            # 修改代码
            # 查询patch状态
            git apply --stat  ../patch/0001-add_lynxi_compile.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check commitid"
                exit 1
            fi
            # 检查patch是否能正常合入（无提示则正常）
            git apply --check ../patch/0001-add_lynxi_compile.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check patch"
                exit 1
            fi
            # 打入patch
            git am ../patch/0001-add_lynxi_compile.patch

            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch apply failed, pls check branch"
                exit 1
            fi

            # 安装python依赖
            pip3 install -r requirements.txt
            if [ $? -ne 0 ];
            then
                echo "[ERROE] requirements install failed"
                exit 1
            fi
        fi
        cd ..
    else
        Warr "pls download yolov7 code from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("yolov7" "yolov7x" "yolov7-tiny-320"
            "yolov7-w6" "yolov7-e6" "yolov7-d6" "yolov7-e6e_6")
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
    Error 'yolov7 code check failed'
fi

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["yolov7"]="./weights/yolov7.pt"
model_list_dict["yolov7x"]="./weights/yolov7x.pt"
model_list_dict["yolov7-tiny-320"]="./weights/yolov7-tiny.pt"
model_list_dict["yolov7-tiny-416"]="./weights/yolov7-tiny.pt"
model_list_dict["yolov7-w6"]="./weights/yolov7-w6.pt"
model_list_dict["yolov7-e6"]="./weights/yolov7-e6.pt"
model_list_dict["yolov7-d6"]="./weights/yolov7-d6.pt"
model_list_dict["yolov7-e6e_6"]="./weights/yolov7-e6e.pt"  

# 其余模型自行下载采用同样方式添加(内存太小会失败)
# model_list_dict["yolov7-tiny-silu"]="./weights/yolov7-tiny-silu.pt"  # 加载方式不一样

for model_name in "${model_list[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}

    if [[ $model_name =~ yolov7-(e6e_6|e6|w6)$ ]]; then
        model_shape=1280
        x7_mode=1
    elif [[ $model_name =~ yolov7-tiny-320$ ]]; then
        model_shape=320
    elif [[ $model_name =~ yolov7-tiny-416$ ]]; then
        model_shape=416
    else
        model_shape=640
        x7_mode=1
    fi

    for batch_size in ${batch_list[@]};
    do
        check_model $runtime_model_path $model_url

        # 3. build model
        Build_model $runtime_model_path $model_shape

        # 4. model compare
        Run_compare $runtime_model_path $model_shape $model_name

        if [ -n $TEST_GOLDEN ] && [[ $TEST_GOLDEN -eq 1 ]]
        then
            Info "Test Golden mode, skip val"
        else
            # 5. model eva
            if [ $have_dataset -ne 0 ]
            then
                Warr 'dataset not exit, so skip model eva'
            else
                Run_val $runtime_model_path $model_shape $model_name
            fi
        fi

        # 6. perf model
        Run_perf $model_name
    done

done
