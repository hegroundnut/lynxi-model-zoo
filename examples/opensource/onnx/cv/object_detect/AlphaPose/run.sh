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
    model=$1
    msg="start do model: ${model} without quant"
    Info $msg
    python3 lynxi_model_build.py --model ${model} \
                                    --variance 255 255 255 \
                                    --mean 103.53 116.535 122.5 \
                                    --imgsz 256 192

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
                                        --variance 255 255 255 \
                                        --mean 103.53 116.535 122.5 \
                                        --imgsz 256 192   \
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
    onnx_model=$1
    net_name=$2
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "${net_name}_b")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to compare: ${name}"
        Info $msg
        python3 model_compare.py --apu-model $name \
                                --onnx-model $onnx_model  \
                                --variance 255 255 255 \
                                --mean 103.53 116.535 122.5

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

    model_names=$(ls ${model_path} | grep "${net_name}_b")

    for name in ${model_names}
    do
        model=${model_path}'/'${name}'/Net_0'
        model_list+=($model)
    done

    for name in ${model_list[@]}
    do
        msg="start to val: ${name}"
        Info $msg
        python3 val.py --checkpoint ${name} \
                        --cfg ./AlphaPose/configs/halpe_26/resnet/256x192_res50_lr1e-3_1x.yaml \
                        --dataset ${runtime_dataset_root}   \
                        --batch 1 \
                        --num_workers 1

        if [ $? -ne 0 ]
        then
            msg="${name} run halpe val failed"
            Error $msg
            exit 1
        else
            msg="${name} run halpe val success"
            Info $msg
        fi
    done
}

function Run_perf() {
    net_name=$1
    model_list=()
    # 自动获取当前lyngor版本编译生成物
    model_path='./runtime/'$(python3 -c "import lyngor; print(f'Lyngor_{lyngor.version}_{lyngor.build_version}')" |xargs bash -c 'ls ./runtime | grep ${0}')

    model_names=$(ls ${model_path} | grep "${net_name}_b")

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
runtime_code_path='./AlphaPose/'

function check_dataset() {
    source_file=$1
    if [ -f ${runtime_dataset_root}'/annotations/halpe_val_v1.json' ]
    then
        Info 'coco2017 and halpe dataset exits'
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
        if [ "$commit_msg" == 'fix_cpu_build' ]
        then
            Info 'AlphaPose code done'
        else
            git checkout c60106d19afb443e964df6f06ed1842962f5f1f7

            # # 安装cython_bbox
            # python3 -c "import cython_bbox"
            # if [ $? -ne 0 ];
            # then
            #     Info 'install cython_bbox'
            #     pip3 install ./cython_bbox
            #     if [ $? -ne 0 ];
            #     then
            #         Error "cython_bbox install failed"
            #         exit 1
            #     fi
            # fi

            # 安装python依赖
            pip3 install halpecocotools
            if [ $? -ne 0 ];
            then
                Error "halpecocotools install failed"
                exit 1
            fi

            # 修改代码
            # 查询patch状态
            git apply --stat  ../patch/0001-fix_cpu_build.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check commitid"
                exit 1
            fi
            # 检查patch是否能正常合入（无提示则正常）
            git apply --check ../patch/0001-fix_cpu_build.patch
            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch error, pls check patch"
                exit 1
            fi
            # 打入patch
            git am ../patch/0001-fix_cpu_build.patch

            if [ $? -ne 0 ];
            then
                echo "[ERROE] patch apply failed, pls check branch"
                exit 1
            fi

            python3 setup.py build develop
            if [ $? -ne 0 ];
            then
                echo "[ERROE] alphapose code install failed"
                exit 1
            fi
        fi
        cd ..

    else
        Warr "pls download AlphaPose code from ${source_file} and retry"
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
    Error 'AlphaPose code check failed'
fi

# 存储多个模型信息
declare -A model_list_dict

model_list_dict["halpe26_fast_res50_256x192"]="./weights/halpe26_fast_res50_256x192.pth"

for model_name in "${!model_list_dict[@]}";
do
    Info "start to do ${model_name}"
    runtime_model_path=${model_list_dict[$model_name]}

    check_model $runtime_model_path $model_url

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
