import os
import datetime
import argparse
from functools import partial

import torch
from torchvision import transforms
from torch.utils.data import DataLoader

from metrics import *
from dataset import *
from callback import LossHistory
from config.config import get_config
from models.msa_unet import SegNet, RefineFD
from warmup_scheduler import GradualWarmupScheduler
from utils import train_one_epoch, evaluate, randomSeed, worker_init_fn

import logging
from logger import setup_logger

def main(cfg):
    # seed
    seed = cfg.DATA.SEED
    randomSeed(seed)

    device = torch.device(cfg.TRAIN.DEVICE if torch.cuda.is_available() else "cpu")
    if os.path.exists("./weights") is False:
        os.makedirs("./weights")

    # dataset
    crop_size = cfg.DATA.CROP_SIZE
    data_path = cfg.DATA.DATASET_PATH
    batch_size = cfg.DATA.BATCH_SIZE

    train_set = TrainSetLoader(dataset_dir=data_path, dataset_name=cfg.DATA.DATASET_NAME,
                               patch_size=crop_size, img_norm_cfg=None)
    train_loader = DataLoader(dataset=train_set, num_workers=cfg.DATA.NUM_WORKERS,
                              batch_size=batch_size, shuffle=True)
    test_set = TestSetLoader(data_path, cfg.DATA.DATASET_NAME,
                             cfg.DATA.DATASET_NAME, img_norm_cfg=None)
    test_loader = DataLoader(dataset=test_set, num_workers=1, batch_size=1, shuffle=False)

    # model
    model = RefineFD(cfg).to(device)

    # initial weight
    logger.info("Initial weights: " + cfg.MODEL.WEIGHT)
    if cfg.MODEL.WEIGHT != 'None':
        model_dict = model.state_dict()
        pretrained_dict = torch.load(cfg.MODEL.WEIGHT, map_location=device, weights_only=True)
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)
        print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
        print("\nFail To Load Key:", str(no_load_key)[:2000], "……\nFail To Load Key num:", len(no_load_key))

    # optimizer
    base_lr = cfg.TRAIN.BASE_LR
    min_lr = cfg.TRAIN.MIN_LR
    iter = train_set.__len__() // cfg.DATA.BATCH_SIZE
    warmup_steps = iter * cfg.TRAIN.WARMUP_EPOCHS
    max_iter = iter * cfg.TRAIN.EPOCHS
    if cfg.MODEL.FREEZE:
        optim = torch.optim.Adam(
            model.graph_model.parameters(),
            lr=cfg.TRAIN.BASE_LR
        )
    else:
        optim = torch.optim.Adam(
            model.seg_model.parameters(),
            lr=cfg.TRAIN.BASE_LR
        )
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optim,
                                                                  T_max=cfg.TRAIN.EPOCHS - cfg.TRAIN.WARMUP_EPOCHS,
                                                                  eta_min=1e-5)
    scheduler = GradualWarmupScheduler(optim, multiplier=1, total_epoch=cfg.TRAIN.WARMUP_EPOCHS,
                                       after_scheduler=scheduler_cosine)
    logger.info("base_lr: {:e}, min_lr: {:e}, max_iter: {:f}, warmup_steps: {:f}".format(base_lr,
                                                                                      min_lr,
                                                                                      max_iter,
                                                                                      warmup_steps))

    # save loss
    time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
    save_dir = "logs/loss"
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    log_dir = os.path.join(save_dir, "loss_" + str(time_str))
    loss_history = LossHistory(log_dir, model, input_shape=cfg.DATA.CROP_SIZE)
    epoch_step = train_set.__len__() // cfg.DATA.BATCH_SIZE
    epoch_step_val = test_set.__len__() // cfg.DATA.BATCH_SIZE
    logger.info("Using {} Loss.".format(cfg.TRAIN.LOSS))

    iou_metric = SigmoidMetric()
    nIoU_metric = SamplewiseSigmoidMetric()
    iou_metric.reset()
    nIoU_metric.reset()
    best_iou = 0.
    best_nIoU = 0.
    for epoch in range(1, cfg.TRAIN.EPOCHS+1):
        # train
        train_loss = train_one_epoch(cfg=cfg,
                                    model=model,
                                    optimizer=optim,
                                    data_loader=train_loader,
                                    device=device,
                                    epoch=epoch)
        scheduler.step()

        # validate
        val_loss, val_acc, val_IoU, val_nIoU = evaluate(cfg=cfg,
                                                        model=model,
                                                        iou_metric=iou_metric,
                                                        nIoU_metric=nIoU_metric,
                                                        data_loader=test_loader,
                                                        device=device,
                                                        epoch=epoch)

        logger.info("[epoch {}] train_loss: {:.4f}, lr: {:.6f}".format(epoch,
                                                                      train_loss,
                                                                      scheduler.get_last_lr()[0]))
        logger.info("[epoch {}] val_loss: {:.4f}, val_acc: {:.4f}, val_IoU: {:.4f}, val_nIoU: {:.4f}".format(epoch,
                                                                                                             val_loss,
                                                                                                             val_acc,
                                                                                                             val_IoU,
                                                                                                             val_nIoU))
        loss_history.append_loss(train_loss / epoch_step, val_loss / epoch_step_val)

        # save model
        if val_IoU > best_iou:
            best_iou = val_IoU
            torch.save(model.state_dict(), "./weights/" + time_str + "_best_iou_model.pth")
        if val_nIoU > best_nIoU:
            best_nIoU = val_nIoU
            torch.save(model.state_dict(), "./weights/" + time_str + "_best_niou_model.pth")
        torch.save(model.state_dict(), "./weights/latest_model.pth")

    logger.info("best_IoU: {:.4f}, best_nIoU: {:.4f}".format(best_iou, best_nIoU))
    loss_history.writer.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default='./datasets/')
    parser.add_argument("--dataset_name", default='IRSTD-1K', type=str)
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--base_lr', type=float, default=0.003, help='warmup end lr')
    parser.add_argument('--min_lr', type=float, default=0.00003, help='min lr')
    parser.add_argument('--weight', type=str, default=r'None', help='initial weights path')
    parser.add_argument('--device', default='cuda:0', help='device id (i.e. 0 or 0,1 or cpu)')
    parser.add_argument('--img_size', type=int, default=256, help='input image size')
    parser.add_argument('--loss', type=str, default='SoftIoU', help='loss type')
    parser.add_argument('--logs_dir', type=str, default='logs', help='logs dir')
    parser.add_argument('--freeze', type=bool, default=False, help='freeze SegNet')
    parser.add_argument('--seed', type=int, default=41, help='random seed')

    args, unparsed = parser.parse_known_args()
    cfg = get_config(args)
    if not os.path.exists(args.logs_dir):
        os.mkdir(args.logs_dir)
    setup_logger(args.logs_dir)
    logger = logging.getLogger()
    logger.info('Parsed arguments:')
    logger.info(cfg.dump())

    main(cfg)

