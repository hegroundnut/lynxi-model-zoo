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

    shape_list=(640 640 800 1280)
    length=${#shape_list[@]}
    half_length=$(( $length / 2 ))
    for ((i=0; i<${half_length}; i++)); do
        h=${shape_list[2*i]}
        w=${shape_list[2*i+1]}
        msg="start do model: ${model} without quant and inputshape: ${h}x${w}"
        Info $msg

        python3 lynxi_model_build.py --model ${model} \
                                    --input_nodes input.1 \
                                    --imgsz ${h} ${w}    \
                                    --batch_size ${batch_size}  \
                                    --mean 127.5   \
                                    --variance 128.0
        if [ $? -ne 0 ]
        then
            msg="${model} without quant failed"
            Error $msg
            exit 1
        else
            msg="${model} without quant success"
            Info $msg
        fi

        quant_images_path=${PROJECT_ROOT}/dataset/WiderFace/quant_image/

        if [ -d ${quant_images_path} ]; then
            count=$(find ${quant_images_path} -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.gif" \) | wc -l)
            if [ $count -gt 0 ]; then
                msg="start do model: ${model} with quant and inputshape: ${h}x${w}"
                Info $msg
                python3 lynxi_model_build.py --model ${model} \
                                            --input_nodes input.1  \
                                            --imgsz ${h} ${w}    \
                                            --batch_size ${batch_size}  \
                                            --mean 127.5   \
                                            --variance 128.0    \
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
    done

}

function Run_compare() {
    onnx_model=$1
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
        w=1280
        h=800
        if [[ ${name} =~ 'h640_w640' ]] 
        then
            w=640
            h=640
        fi        
        python3 lyncompare.py --onnx-model ${onnx_model} \
                              --apu-model ${name}   \
                              --imgsz ${h} ${w}   \
                              --mean 127.5 \
                              --variance 128.0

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
    dataset_dir=$2
    evaluate_path=$3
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

    model_names=$(ls ${model_path} | grep "_b${batch_size}")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        w=640
        h=640

        save_folder_name='./val_result/widerface_txt'
        if [[ $name =~ 'Net_0' ]]
        then
            if [[ ! ${name} =~ 'h640_w640' ]] 
            then
                w=1280
                h=800
            fi

            save_folder_name=$save_folder_name"_h${h}_w${w}_apu"
            if [[ $name =~ 'quant' ]]
            then
                save_folder_name=$save_folder_name'_quant'
            fi
        fi

        save_folder_name=${save_folder_name}'/'
        msg="start to val: ${name}"
        Info $msg
        python3 lyn_val.py --weights ${name} \
                           --imgsize ${h} ${w}  \
                           --save_folder ${save_folder_name}    \
                           --dataset_folder ${dataset_dir}/images/

        if [ $? -ne 0 ]
        then
            msg="${name} model val failed"
            Error $msg
            exit 1
        else
            msg="${name} model val success"
            Info $msg
        fi

        # 调用脚本进行数据集验证
        cd $evaluate_path
        if [ ! -f bbox.cpython-36m-x86_64-linux-gnu.so ]
        then
            # build
            python3 setup.py build_ext --inplace
        fi

        python3 evaluation.py -p $SAMPLE_ROOT'/'$save_folder_name

        cd $SAMPLE_ROOT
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
runtime_dataset_root='./datasets/WIDER_val'
runtime_model_path='./weights/scrfd_500m.onnx'
runtime_code_path='./yolov5-face/'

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
    if [ -f ${runtime_dataset_root}'/wider_val.txt' ]
    then
        Info 'widerface dataset exist'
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
        cd ${runtime_code_path}
        # check commit
        commit_msg=$(git log -1 --pretty=%B);
        if [ "$commit_msg" == 'Update README.md' ]
        then
            Info 'widerface evaluate tool done'
        else
            git checkout 3d1cb7ab282dc00b7c9ff0ab4335e24ece7d1bed

            # 安装python依赖
            pip3 install -r ../requirements.txt
            if [ $? -ne 0 ];
            then
                echo "[ERROE] requirements install failed"
                exit 1
            fi
        fi
        cd ..
    else
        Warr "pls download widerface evaluate tool from ${source_file} and retry"
        exit 1
    fi
}

# 1. load config
batch_list=(1 4)
model_list=("scrfd_500m")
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

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["scrfd_500m"]="./weights/scrfd_500m.onnx"

check_dataset $dataset_url
have_dataset=$?

for model_name in "${model_list[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}
    # 2. check config and evn
    check_model $model_url

    for batch_size in ${batch_list[@]};
    do
        # 3. build model
        Build_model $runtime_model_path

        # 4. model compare
        Run_compare $runtime_model_path

        evaluate_path=${runtime_code_path}"/widerface_evaluate"
        if [ -n $TEST_GOLDEN ] && [[ $TEST_GOLDEN -eq 1 ]]
        then
            Info "Test Golden mode, skip val"
        else
            # 5. model val
            if [[ ${have_dataset} -ne 0 || ${batch_size} -ne 1 ]]
            then
                Warr "NO dataset or batch_size != 1, skip model val"
            else
                Run_val $runtime_model_path $runtime_dataset_root $evaluate_path
            fi
        fi

        # 5. perf model
        Run_perf
    done
done
