#!/bin/bash

SAMPLE_ROOT=${PWD}
PROJECT_ROOT=${SAMPLE_ROOT}'/../../../../../../'

# Log function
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
    model_type=$2
    model_shape=$3
    echo $model_type
    
    msg="start do model: ${model} without quant"
    Info $msg
    python3 lynxi_model_build.py --model ${model} \
                                --batch_size ${batch_size}  \
                                --imgsz ${model_shape[0]} ${model_shape[1]} \
                                --yolox_model_name ${model_type} 
                            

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
                                        --batch_size ${batch_size}  \
                                        --imgsz ${model_shape[0]} ${model_shape[1]} \
                                        --yolox_model_name ${model_type} \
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
    net_name=$1
    torch_model=$2
    model_shape=$3
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')
    if [[ $net_name =~ yolov3$ ]]; then
        grep_flag='yolox_darknet'
    else
        grep_flag=${net_name}
    fi
    model_names=$(ls ${model_path} | grep "${grep_flag}" | grep "_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to compare: ${name}"
        Info $msg
        python3 model_compare.py --model ${name} \
                                    --torchmodel ${torch_model}  \
                                    --net_name ${net_name}  \
                                    --imgsz ${model_shape[0]} ${model_shape[1]} 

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
    model_type=$2
    model_shape=$3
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
    if [[ $model_type =~ yolov3$ ]]; then
        grep_flag='yolox_darknet'
    else
        grep_flag=${model_type}
    fi
    model_names=$(ls ${model_path} | grep "${grep_flag}" | grep "_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done
    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 lynxi_val.py -n ${model_type} \
                             -b 1 \
                             --conf 0.001 \
                             -c ${name} \
                             --fuse \
                             --imgsz ${model_shape[0]} ${model_shape[1]} 

        if [ $? -ne 0 ]
        then
            msg="${name} run coco val2017 failed"
            Error $msg
            exit 1
        else
            msg="${name} run coco val2017 success"
            Info $msg
        fi
    done
}

function Run_perf() {
    model_type=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')
    if [[ $model_type =~ yolov3$ ]]; then
        grep_flag='yolox_darknet'
    else
        grep_flag=${model_type}
    fi
    model_names=$(ls ${model_path} | grep "${grep_flag}" | grep "_b${batch_size}")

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
runtime_code_path='./YOLOX/'

export YOLOX_DATADIR=${runtime_dataset_root}

function check_dataset() {
    source_file=$1
    if [ -f ${runtime_dataset_root}'/coco/val2017.txt' ]
    then
        Info 'coco2017 dataset exists'
        return 0
    else
        Warr "pls download dataset from ${source_file} and put to ./YOLOX/datasets/"
        return 1
    fi
}

function check_model() {
    source_file=$1
    if [ -f ${runtime_model_path} ]
    then
        Info "${runtime_model_path} exists"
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
        if [ "$commit_msg" == 'fix_lynxi_multibatch_input' ]
        then
            Info 'YOLOX code done'
        else
            echo "patching"
            git checkout ac58e0a5e68e57454b7b9ac822aced493b553c53
            # 修改代码
            # 查询patch状态
            git apply --stat --whitespace=fix ../patch/0001-fix_yolox_lynxi.patch
            echo $?
            if [ $? -ne 0 ];
            then 
                echo "[ERROR] patch error, pls check committed"
                exit 1
            fi
            # 检查patch是否能正常合入（无提示则正常）
            git apply --check ../patch/0001-fix_yolox_lynxi.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROR] patch error, pls check patch"
                exit 1
            fi
            # 打入patch
            git am ../patch/0001-fix_yolox_lynxi.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROR] patch apply failed, pls check branch"
                exit 1
            fi

            # 安装python依赖
            pip3 install -r requirements.txt
            if [ $? -ne 0 ];
            then
                echo "[ERROR] requirements install failed"
                exit 1
            fi
        fi
        cd ..
    else
        Warr "pls download yolox code from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("yolox_s" "yolox_l" "yolox_m" "yolox_x"
            "yolov3" "yolox_nano" "yolox_tiny")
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
    Error 'yolox code check failed'
fi

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["yolox_s"]="./weights/yolox_s.pth"
model_list_dict["yolox_l"]="./weights/yolox_l.pth"
model_list_dict["yolox_m"]="./weights/yolox_m.pth"
model_list_dict["yolox_x"]="./weights/yolox_x.pth"
model_list_dict["yolov3"]="./weights/yolox_darknet.pth"
model_list_dict["yolox_nano"]="./weights/yolox_nano.pth"
model_list_dict["yolox_tiny"]="./weights/yolox_tiny.pth"

for model_name in "${model_list[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}
    check_model $model_url

    if [[ $model_name =~ yolox_nano$ ]]; then
        model_shape=(416 416)
    elif [[ $model_name =~ yolox_tiny$ ]]; then
        model_shape=(416 416)
    else
        model_shape=(640 640)
    fi

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path $model_name $model_shape

        # 4. model compare
        Run_compare $model_name $runtime_model_path $model_shape

        if [ -n $TEST_GOLDEN ] && [[ $TEST_GOLDEN -eq 1 ]]
        then
            Info "Test Golden mode, skip val"
        else
            # 5. model eval
            if [ $have_dataset -ne 0 ]
            then
                Warr 'dataset not exit, so skip model eval'
            else
                Run_val $runtime_model_path $model_name $model_shape
            fi
        fi

        # 6. perf model
        Run_perf  $model_name
    done
done
