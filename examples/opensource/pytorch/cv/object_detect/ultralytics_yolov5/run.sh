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
    post_model=(0 1)
    model=$1
    input_shape=$2
    for post in ${post_model[@]}
    do
        msg="start do model: ${model} without quant and post: ${post}"
        Info $msg
        python3 lynxi_model_build.py --model ${model} \
                                        --variance 255 \
                                        --imgsz ${input_shape} ${input_shape}   \
                                        --batch_size ${batch_size}  \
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
                                            --imgsz ${input_shape} ${input_shape}   \
                                            --batch_size ${batch_size}  \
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

    model_names=$(ls ${model_path} | grep "${net_name}_b${batch_size}")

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

    model_names=$(ls ${model_path} | grep "${net_name}_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 lynxi_val.py --data ./yolov5/data/coco.yaml \
                            --weights ${name} \
                            --imgsz $input_shape    \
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

    model_names=$(ls ${model_path} | grep "${net_name}_b${batch_size}")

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
runtime_code_path='./yolov5/'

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
        if [ "$commit_msg" == 'add_yolov5s_out' ]
        then
            Info 'yolov5 code done'
        else
            git checkout v7.0
            # 修改代码
            # 查询patch状态
            git apply --stat  ../patch/0001-yolov5_fix_5dims_permute.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check commitid"
                exit 1
            fi
            # 检查patch是否能正常合入（无提示则正常）
            git apply --check ../patch/0001-yolov5_fix_5dims_permute.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check patch"
                exit 1
            fi
            # 打入patch
            git am ../patch/0001-yolov5_fix_5dims_permute.patch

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
        Warr "pls download yolov5 code from ${source_file} and retry"
        exit 1
    fi
}

# 默认的 batch_list
default_batch_list=(1 4)

# 1. load config file
while [[ $# -gt 0 ]]; do
    if [ "$1" = "-f" ]; then
        file_conf=$2
        shift 2
    elif [ "$1" = "-b" ]; then
        shift
        batch_list=()
        while [[ $1 != -* && ! -z $1 ]]; do
            batch_list+=($1)
            shift
        done
    else
        echo "Invalid option: $1"
        exit 1
    fi
done

# 如果 batch_list 数组为空，则使用默认值
if [ ${#batch_list[@]} -eq 0 ]; then
    batch_list=("${default_batch_list[@]}")
fi
source $file_conf

echo "Batch list: ${batch_list[@]}"

# 2. check config and evn
check_dataset $dataset_url
have_dataset=$?

check_code $code_url
if [ $? -ne 0 ]
then
    Error 'yolov5 code check failed'
fi

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["yolov5s"]="./weights/yolov5s.pt"
model_list_dict["yolov5s6"]="./weights/yolov5s6.pt"
model_list_dict["yolov5s_6"]="./weights/yolov5s.pt"
model_list_dict["yolov5s-relu"]="./weights/yolov5s-relu.pt"            
model_list_dict["yolov5s-leakyrelu"]="./weights/yolov5s-leakyrelu.pt"   
model_list_dict["yolov5x"]="./weights/yolov5x.pt"                       
model_list_dict["yolov5m6"]="./weights/yolov5m6.pt"                
model_list_dict["yolov5x6"]="./weights/yolov5x6.pt"   

# 其余模型自行下载采用同样方式添加
# model_list_dict["yolov5n6"]="./weights/yolov5n6.pt"
# model_list_dict["yolov5l6"]="./weights/yolov5l6.pt"

for model_name in "${!model_list_dict[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}

    # 注意：这里如果模型命名包含yolov5s_v6.0这种会被误识别
    if [[ $model_name == *"6" ]]; then
        model_shape=1280
        x7_mode=1
    else
        model_shape=640
        x7_mode=1
    fi

    check_model $runtime_model_path $model_url

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path $model_shape

        # 4. model compare
        Run_compare $runtime_model_path $model_shape $model_name

        # 5. model eva
        if [ $have_dataset -ne 0 ]
        then
            Warr 'dataset not exit, so skip model eva'
        else
            Run_val $runtime_model_path $model_shape $model_name
        fi

        # 6. perf model
        Run_perf $model_name
    done

done
