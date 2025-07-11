
import argparse
import os
import sys
import json
from pathlib import Path
import random
import warnings
from loguru import logger

import torch
import torch.backends.cudnn as cudnn
from torch.nn.parallel import DistributedDataParallel as DDP

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'YOLOX'  # YOLOX root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from yolox.core import launch
from yolox.models import create_yolox_model
from yolox.exp import get_exp
from yolox.utils import (
    configure_module,
    configure_nccl,
    fuse_model,
    get_local_rank,
    get_model_info,
    setup_logger
)

PYTHON_COMMON_ROOT = FILE.parents[6] / 'python'
if str(PYTHON_COMMON_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_COMMON_ROOT))  # add PYTHON_COMMON_ROOT to PATH

from excuter import lynxiInfer, torchInfer, pad_to_batch

def parse_opt():
    parser = argparse.ArgumentParser("YOLOX Eval")
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")
   
    # distributed
    parser.add_argument(
        "--dist-backend", default="nccl", type=str, help="distributed backend"
    )
    parser.add_argument(
        "--dist-url",
        default=None,
        type=str,
        help="url used to set up distributed training",
    )
    parser.add_argument("-b", "--batch-size", type=int, default=64, help="batch size")
    parser.add_argument(
        "-d", "--devices", default=None, type=int, help="device for training"
    )
    parser.add_argument(
        "--num_machines", default=1, type=int, help="num of node for training"
    )
    parser.add_argument(
        "--machine_rank", default=0, type=int, help="node rank for multi-node training"
    )
    parser.add_argument(
        "-f",
        "--exp_file",
        default=None,
        type=str,
        help="please input your experiment description file",
    )
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="ckpt for eval")
    parser.add_argument("--conf", default=None, type=float, help="test conf")
    parser.add_argument("--nms", default=None, type=float, help="test nms threshold")
    parser.add_argument("--tsize", default=None, type=int, help="test img size")
    parser.add_argument("--seed", default=None, type=int, help="eval seed")
    parser.add_argument(
        "--fp16",
        dest="fp16",
        default=False,
        action="store_true",
        help="Adopting mix precision evaluating.",
    )
    parser.add_argument(
        "--fuse",
        dest="fuse",
        default=False,
        action="store_true",
        help="Fuse conv and bn for testing.",
    )
    parser.add_argument(
        "--trt",
        dest="trt",
        default=False,
        action="store_true",
        help="Using TensorRT model for testing.",
    )
    parser.add_argument(
        "--legacy",
        dest="legacy",
        default=False,
        action="store_true",
        help="To be compatible with older versions",
    )
    parser.add_argument(
        "--test",
        dest="test",
        default=False,
        action="store_true",
        help="Evaluating on test-dev set.",
    )
    parser.add_argument(
        "--speed",
        dest="speed",
        default=False,
        action="store_true",
        help="speed test only.",
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument('--mean', nargs='+', type=float, default=[0.0], help='norm mean')
    parser.add_argument('--variance', nargs='+', type=float, default=[1.0], help='norm std')
    parser.add_argument('--imgsz', nargs='+', type=int, default=[640, 640], help='norm img size')
    parser = parser.parse_args()
    return parser

@logger.catch
def main(exp, args, num_gpu):
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn(
            "You have chosen to seed testing. This will turn on the CUDNN deterministic setting, "
        )

    is_distributed = False

    # set environment variables for distributed training
    configure_nccl()
    cudnn.benchmark = True

    rank = get_local_rank()

    file_name = os.path.join(exp.output_dir, args.experiment_name)

    if rank == 0:
        os.makedirs(file_name, exist_ok=True)

    setup_logger(file_name, distributed_rank=rank, filename="val_log.txt", mode="a")
    logger.info("Args: {}".format(args))

    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)

    use_lynxi = False
    use_torch = False
    model = None
    if 'Net_0' in args.ckpt:
        print("using lynxi")
        use_lynxi = True
        model = lynxiInfer(args.ckpt, cover_type=False)
        args.batch_size = model.batch_size
    elif 'torchscripth' in args.ckpt:
        print('using torchscript')
        model = torchInfer(args.ckpt)
    elif '.pth' in args.ckpt:
        print('using torch')
        use_torch = True
        model = exp.get_model()
        ckpt = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        model.cpu()
        model.eval()

    evaluator = exp.get_evaluator(args.batch_size, is_distributed, args.test, args.legacy, use_torch=use_torch, imgsz=args.imgsz)
    evaluator.per_class_AP = True
    evaluator.per_class_AR = True

    ckpt_file = args.ckpt

    if use_torch:
        ckpt = torch.load(ckpt_file, map_location=torch.device('cpu'))
        model.load_state_dict(ckpt["model"])
        model.eval()

    logger.info("loading checkpoint from {}".format(ckpt_file))
    loc = "cuda:{}".format(rank)
    logger.info("loaded checkpoint done.")
 
    if is_distributed:
        model = DDP(model, device_ids=[rank])

    if args.fuse:
        if use_torch:
            logger.info("\tFusing model...")
            model = fuse_model(model)
            
    trt_file = None
    decoder = None

    # start evaluate
    *_, summary = evaluator.evaluate(
        model, is_distributed, args.fp16, trt_file, decoder, exp.test_size, use_lynxi=use_lynxi, use_torch=use_torch)
    logger.info("\n" + summary)


if __name__ == "__main__":
    configure_module()
    args = parse_opt()
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    num_gpu = 0

    dist_url = "auto" if args.dist_url is None else args.dist_url
    launch(
        main,
        num_gpu,
        args.num_machines,
        args.machine_rank,
        backend=args.dist_backend,
        dist_url=dist_url,
        args=(exp, args, num_gpu),
    )