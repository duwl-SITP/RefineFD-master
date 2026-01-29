"""
File name: config.py
Created on: Wed Dec 18, 2024 16:01:04
Author: duwl
Description:
"""
import os
import yaml
from yacs.config import CfgNode as CN

_C = CN()

# Base config files
_C.BASE = ['']

# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
_C.DATA.SEED = 41
# Batch size for a single GPU, could be overwritten by command line argument
_C.DATA.BATCH_SIZE = 128
# Path to dataset, could be overwritten by command line argument
_C.DATA.DATASET_PATH = '/your/path/to/dataset'
# dataset name
_C.DATA.DATASET_NAME = 'dataset_name'
# Input base size
_C.DATA.BASE_SIZE = 320
# Input crop size
_C.DATA.CROP_SIZE = 256
# Test image size
_C.DATA.TEST_SIZE = None
# Test Batch size
_C.DATA.TEST_BATCH_SIZE = 1
# Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.
_C.DATA.PIN_MEMORY = True
# Number of data loading threads
_C.DATA.NUM_WORKERS = 4
# Save img dir
_C.DATA.SAVE_DIR = './results'
# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Pretrain weight
_C.MODEL.WEIGHT = None
# freeze SegNet
_C.MODEL.FREEZE = True
# Number of classes, overwritten in data preparation
_C.MODEL.NUM_CLASSES = 1
# Input channel
_C.MODEL.IN_CHANNELS = 1
# Embed dim
_C.MODEL.EMBED_DIMS = [32, 48, 64, 80]
# Model depth
_C.MODEL.DEPTHS = [2, 2, 2, 2]
# block branch num
_C.MODEL.BRANCH_NUM = 4
# block branch ratio
_C.MODEL.BRANCH_RATIO = 0.25
# block deploy
_C.MODEL.DEPLOY = False
# deploy block param
_C.MODEL.CAL_DEPLOY_PARAM = False
# thresh
_C.MODEL.THRESHOLD = 0.5
# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
# device
_C.TRAIN.DEVICE = 'cuda:0'
# epochs
_C.TRAIN.EPOCHS = 300
# warmup epochs
_C.TRAIN.WARMUP_EPOCHS = 10
# base learning rate
_C.TRAIN.BASE_LR = 1e-3
# min learning rate
_C.TRAIN.MIN_LR = 1e-4
# loss type
_C.TRAIN.LOSS = 'CE'
# deep loss
_C.TRAIN.AUX_LOSS = False

def update_config(config, args):
    config.defrost()
    # merge from specific arguments
    if args.dataset_path:
        config.DATA.DATASET_PATH = args.dataset_path
    if args.dataset_path:
        config.DATA.DATASET_NAME = args.dataset_name
    if args.batch_size:
        config.DATA.BATCH_SIZE = args.batch_size
    if args.img_size:
        config.DATA.CROP_SIZE = args.img_size
    if args.weight:
        config.MODEL.WEIGHT = args.weight
    if args.num_classes:
        config.MODEL.NUM_CLASSES = args.num_classes
    if args.device:
        config.TRAIN.DEVICE = args.device
    if args.epochs:
        config.TRAIN.EPOCHS = args.epochs
    if args.loss:
        config.TRAIN.LOSS = args.loss
    if args.base_lr:
        config.TRAIN.BASE_LR = args.base_lr
    if args.min_lr:
        config.TRAIN.MIN_LR = args.min_lr
    if args.freeze is not None:
        config.MODEL.FREEZE = args.freeze
    if args.seed:
        config.DATA.SEED = args.seed

    if config.DATA.TEST_SIZE is None:
        config.DATA.TEST_SIZE = config.DATA.CROP_SIZE
    if config.DATA.TEST_BATCH_SIZE is None:
        config.DATA.TEST_BATCH_SIZE = 1
    config.freeze()

def update_test_config(config, args):
    config.defrost()
    # merge from specific arguments
    if args.dataset_path:
        config.DATA.DATASET_PATH = args.dataset_path
    if args.dataset_path:
        config.DATA.DATASET_NAME = args.dataset_name
    if args.weight:
        config.MODEL.WEIGHT = args.weight
    if args.num_classes:
        config.MODEL.NUM_CLASSES = args.num_classes
    if args.device:
        config.TRAIN.DEVICE = args.device
    if args.freeze is not None:
        config.MODEL.FREEZE = args.freeze
    if args.deploy:
        config.MODEL.DEPLOY = args.deploy

    config.freeze()

def get_config(args):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = _C.clone()
    update_config(config, args)

    return config

def get_test_config(args):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = _C.clone()
    update_test_config(config, args)

    return config