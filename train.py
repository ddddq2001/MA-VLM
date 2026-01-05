import argparse
import pdb

import torch
import os
import numpy as np
from timeit import default_timer as timer
import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from dassl.utils import setup_logger, set_random_seed, collect_env_info
from dassl.config import get_cfg_default
from dassl.engine import build_trainer

# custom
# import dataset.oxford_pets
# import dataset.oxford_flowers
# import dataset.fgvc_aircraft
# import dataset.dtd
# import dataset.eurosat
# import dataset.stanford_cars
# import dataset.food101
# import dataset.sun397
# import dataset.caltech101
# import dataset.ucf101
# import dataset.imagenet
from dataset.clipfeat import *
# import dataset.mydataset

# import dataset.imagenet_sketch
# import dataset.imagenetv2
# import dataset.imagenet_a
# import dataset.imagenet_r

#import trainers.coop
# import trainers.coop_5fold
# from trainers.coop_5fold import CoOp5f

import trainers.coop_5fold
from trainers.coop_5fold import CoOp5f

# import trainers.xc
# from trainers.xc import CoOp5f
# import trainers.myclip
# import trainers.cocoop
# import trainers.zsclip

# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
device=torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    optkeys = list(args.__dict__.keys())
    optkeys.sort()
    for key in optkeys:
        print("{}: {}".format(key, args.__dict__[key]))
    print("************")
    print("** Config **")
    print("************")
    print(cfg)


def reset_cfg(cfg, args):
    if args.root:
        cfg.DATASET.ROOT = args.root

    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir

    if args.resume:
        cfg.RESUME = args.resume

    if args.seed:
        cfg.SEED = args.seed

    if args.source_domains:
        cfg.DATASET.SOURCE_DOMAINS = args.source_domains

    if args.target_domains:
        cfg.DATASET.TARGET_DOMAINS = args.target_domains

    if args.transforms:
        cfg.INPUT.TRANSFORMS = args.transforms

    if args.trainer:
        cfg.TRAINER.NAME = args.trainer

    if args.backbone:
        cfg.MODEL.BACKBONE.NAME = args.backbone

    if args.head:
        cfg.MODEL.HEAD.NAME = args.head


def extend_cfg(cfg):
    """
    Add new config variables.

    E.g.
        from yacs.config import CfgNode as CN
        cfg.TRAINER.MY_MODEL = CN()
        cfg.TRAINER.MY_MODEL.PARAM_A = 1.
        cfg.TRAINER.MY_MODEL.PARAM_B = 0.5
        cfg.TRAINER.MY_MODEL.PARAM_C = False
    """
    from yacs.config import CfgNode as CN

    cfg.TRAINER.COOP = CN()
    cfg.TRAINER.COOP.N_CTX = 8  # number of context vectors
    cfg.TRAINER.COOP.CSC = False  # class-specific context
    cfg.TRAINER.COOP.CTX_INIT = ""  # initialization words
    cfg.TRAINER.COOP.PREC = "amp"  # fp16, fp32, amp
    cfg.TRAINER.COOP.CLASS_TOKEN_POSITION = "end"  # 'front' or 'end' or 'front'


    cfg.TRAINER.COCOOP = CN()
    cfg.TRAINER.COCOOP.N_CTX = 8  # number of context vectors
    cfg.TRAINER.COCOOP.CTX_INIT = ""  # initialization words
    cfg.TRAINER.COCOOP.PREC = "fp16"  # fp16, fp32, amp

    cfg.DATASET.SUBSAMPLE_CLASSES = "front"  # all, base or new


def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg)

    # 1. From the dataset config file
    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)

    # 2. From the method config file
    if args.config_file:
        cfg.merge_from_file(args.config_file)

    # 3. From input arguments
    reset_cfg(cfg, args)

    # 4. From optional input arguments
    cfg.merge_from_list(args.opts)

    cfg.freeze()

    return cfg


def main(args):
    if not os.path.isdir(args.output_dir):
        os.mkdir(args.output_dir)

    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end

    latest_val_cindex = []
    best_epoch = []
    folds = np.arange(start, end)

    cfg = setup_cfg(args)
    if cfg.SEED >= 0:
        print("Setting fixed seed: {}".format(cfg.SEED))
        set_random_seed(cfg.SEED)
    setup_logger(cfg.OUTPUT_DIR)

    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    # print_args(args, cfg)
    # print("Collecting env info ...")
    # print("** System info **\n{}\n".format(collect_env_info()))

    ### Start 5-Fold CV Evaluation.
    for i in folds:
        start = timer()
        seed_torch(args.seed)
        results_pkl_path = os.path.join(args.output_dir, 'split_latest_val_{}_results.pkl'.format(i))
        if os.path.isfile(results_pkl_path):
            print("Skipping Split %d" % i)
            continue

        train_dataset, val_dataset = clipfeatset.return_splits(from_id=False,
                                                           csv_path='{}/splits_{}.csv'.format(args.split_dir, i), num_shots = args.num_shots)

        print('training: {}, validation: {}'.format(len(train_dataset), len(val_dataset)))
        datasets = (train_dataset, val_dataset)

        trainer = CoOp5f(datasets, i,args, cfg)
        cindex_latest, bestepoch = trainer.train()
        latest_val_cindex.append(cindex_latest)
        best_epoch.append(bestepoch)

        end = timer()
        print('Fold %d Time: %f seconds' % (i, end - start))

    results_latest_df = pd.DataFrame({'folds': folds, 'val_cindex': latest_val_cindex, 'best_epoch':best_epoch})
    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(start, end)
    else:
        save_name = 'summary.csv'

    results_latest_df.to_csv(os.path.join(args.output_dir, 'summary_latest.csv'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--k_start', type=int, default=-1, help='Start fold (Default: -1, last fold)')
    parser.add_argument('--k_end', type=int, default=-1, help='End fold (Default: -1, first fold)')
    parser.add_argument('--k', type=int, default=5, help='Number of folds (default: 5)')
    parser.add_argument('--num-shots', type=int, default=8, help='Number of fewshots sample')
    parser.add_argument('--split_dir', type=str, default='/home/wangdanqiong/Patch-GCN-master/splits/5foldcv/tcga_brca', #'/mnt/sdc/wangdanqiong/splits_gbmlggooo',
                        help='Which cancer type within ./splits/<which_splits> to use for training. Used synonymously for "task" (Default: tcga_blca_100)')
    parser.add_argument("--root", type=str, default="/mnt/sdb/wangdanqiong/hiera_multi/RESULTS_DIRECTORY/patches", help="path to dataset")
    # parser.add_argument("--output_dir", type=str, default="/mnt/sdb/wangdanqiong/coop/1shotseed1_1p1", help="output directory")
    parser.add_argument("--output_dir", type=str, default="/home/wangdanqiong/CoOp-main/results/8shot_ori", help="output directory")
    parser.add_argument(
        "--resume",
        type=str,
        default="",

        help="checkpoint directory (from which the training resumes)",
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="only positive value enables a fixed seed"
    )
    parser.add_argument(
        "--source-domains", type=str, nargs="+", help="source domains for DA/DG"
    )
    parser.add_argument(
        "--target-domains", type=str, nargs="+", help="target domains for DA/DG"
    )
    parser.add_argument(
        "--transforms", type=str, nargs="+", help="data augmentation methods"
    )
    parser.add_argument(
        "--config-file", type=str, default="/home/wangdanqiong/CoOp-main/configs/trainers/CoOp/vit_b16.yaml", help="path to config file"
    )
    parser.add_argument(
        "--dataset-config-file",
        type=str,
        default="/home/wangdanqiong/CoOp-main/configs/datasets/wsi.yaml",
        help="path to config file for dataset setup",
    )
    parser.add_argument("--trainer", type=str, default="CoOp5f", help="name of trainer")
    parser.add_argument("--backbone", type=str, default="", help="name of CNN backbone")
    parser.add_argument("--head", type=str, default="", help="name of head")
    parser.add_argument("--eval-only", action="store_true", help="evaluation only")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="",
        help="load model from this directory for eval-only mode",
    )
    parser.add_argument(
        "--load-epoch", type=int, help="load model weights at this epoch for evaluation"
    )
    parser.add_argument(
        "--no-train", action="store_true", help="do not call trainer.train()"
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="modify config options using the command-line",
    )
    args = parser.parse_args()
    clipfeatset = Clipfeatureset(csv_path='/mnt/sdb/wangdanqiong/slidedata-5fold.csv')
    main(args)
