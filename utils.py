import torch
import os
import sys
import random
import logging
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
from loss_func import get_loss_function
from models.point_sample import point_sample, calculate_uncertainty, \
                                get_uncertain_point_coords_with_randomness, get_uncertain_point_coords_on_grid
logger = logging.getLogger()

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')

def worker_init_fn(worker_id, rank, seed):
    worker_seed = rank + seed
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

def randomSeed(seed=11):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_one_epoch(cfg, model, optimizer, data_loader, device, epoch):
    model.train()
    if cfg.MODEL.FREEZE:
        for param in model.seg_model.parameters():
            param.requires_grad = False
    else:
        for param in model.graph_model.parameters():
            param.requires_grad = False

    feat_criteria = get_loss_function(cfg)
    point_criteria = torch.nn.BCELoss(reduction='mean')

    accu_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()

    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        if cfg.MODEL.FREEZE:
            coarse_logits, point_logits, point_coords = model(images.to(device))
            point_targets = (
                point_sample(
                    labels.to(torch.float).to(device),
                    point_coords,
                    mode="nearest",
                    align_corners=False,
                )
                .squeeze(1)
            )
        else:
            coarse_logits = model(images.to(device))

        if cfg.MODEL.FREEZE:
            point_loss = point_criteria(point_logits.squeeze(1), point_targets)
            loss = point_loss
        else:
            feat_loss = []
            for i in range(len(coarse_logits)):
                logit = coarse_logits[i]
                loss_single = feat_criteria(logit, labels.to(device))
                feat_loss.append(loss_single)
            loss = sum(feat_loss)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        accu_loss += loss.detach()
        data_loader.desc = "[train epoch {}] loss: {:.4f}, lr: {:.6f}".format(epoch,
                                                                                accu_loss.item() / (step + 1),
                                                                                optimizer.state_dict()['param_groups'][0]['lr'])
        if not torch.isfinite(loss):
            logger.info('WARNING: non-finite loss, ending training ', loss)
            sys.exit(1)

    return accu_loss.item() / (step + 1)

def evaluate(cfg, model, iou_metric, nIoU_metric, data_loader, device, epoch):
    iou_metric.reset()
    nIoU_metric.reset()
    model.eval()
    loss_function = get_loss_function(cfg)

    accu_loss = torch.zeros(1).to(device)
    data_loader = tqdm(data_loader, file=sys.stdout)
    with torch.no_grad():
        for step, (img, gt_mask, size, _) in enumerate(data_loader):
            images = img
            labels = gt_mask
            logits = model(images.to(device))
            logits = logits[:, :, :size[0], :size[1]]
            labels = labels[:, :, :size[0], :size[1]]

            iou_metric.update((logits > cfg.MODEL.THRESHOLD).cpu(), labels.cpu())
            nIoU_metric.update((logits > cfg.MODEL.THRESHOLD).cpu(), labels.cpu())
            pixAcc, IoU = iou_metric.get()
            _, nIoU = nIoU_metric.get()

            loss = loss_function(logits, labels.to(device))
            accu_loss += loss.detach()

            data_loader.desc = "[valid epoch {}]loss: {:.4f}, IoU: {:.4f}, nIoU: {:.4f}".format(epoch, accu_loss.item() / (step + 1),
                                                                                                IoU, nIoU)

    return accu_loss.item() / (step + 1), pixAcc, IoU.item(), nIoU.item()

def random_crop(img, mask, patch_size, pos_prob=None):
    h, w = img.shape
    if min(h, w) < patch_size:
        img = np.pad(img, ((0, max(h, patch_size) - h), (0, max(w, patch_size) - w)),
                     mode='constant')  # 将不足 256的一边填充至256
        mask = np.pad(mask, ((0, max(h, patch_size) - h), (0, max(w, patch_size) - w)),
                      mode='constant')  # label 与image 进行相同的变换
        h, w = img.shape

    while 1:
        h_start = random.randint(0, h - patch_size)
        h_end = h_start + patch_size
        w_start = random.randint(0, w - patch_size)
        w_end = w_start + patch_size

        img_patch = img[h_start:h_end, w_start:w_end]
        mask_patch = mask[h_start:h_end, w_start:w_end]

        if pos_prob == None or random.random() > pos_prob:
            break
        elif mask_patch.sum() > 0:
            break

    return img_patch, mask_patch


def Normalized(img, img_norm_cfg):
    return (img - img_norm_cfg['mean']) / img_norm_cfg['std']

def Denormalization(img, img_norm_cfg):
    return img * img_norm_cfg['std'] + img_norm_cfg['mean']

def get_img_norm_cfg(dataset_name, dataset_dir):
    if dataset_name == 'NUAA-SIRST':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'NUDT-SIRST':
        img_norm_cfg = dict(mean=107.80905151367188, std=33.02274703979492)
    elif dataset_name == 'IRSTD-1K':
        img_norm_cfg = dict(mean=87.4661865234375, std=39.71953201293945)
    elif dataset_name == 'SIRST2':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST3':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'NUDT-SIRST-Sea':
        img_norm_cfg = dict(mean=43.62403869628906, std=18.91838264465332)
    elif dataset_name == 'SIRST4':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST5':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST6':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST7':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'IRDST-real':
        img_norm_cfg = {'mean': 101.54053497314453, 'std': 56.49856185913086}
    else:
        with open(dataset_dir + '/' + dataset_name + '/img_idx/train_' + dataset_name + '.txt', 'r') as f:
            train_list = f.read().splitlines()
        with open(dataset_dir + '/' + dataset_name + '/img_idx/test_' + dataset_name + '.txt', 'r') as f:
            test_list = f.read().splitlines()
        img_list = train_list + test_list
        img_dir = dataset_dir + '/' + dataset_name + '/images/'
        mean_list = []
        std_list = []
        for img_pth in img_list:
            try:
                img = Image.open((img_dir + img_pth).replace('//', '/') + '.png').convert('I')
            except:
                try:
                    img = Image.open((img_dir + img_pth).replace('//', '/') + '.jpg').convert('I')
                except:
                    img = Image.open((img_dir + img_pth).replace('//', '/') + '.bmp').convert('I')
            img = np.array(img, dtype=np.float32)
            mean_list.append(img.mean())
            std_list.append(img.std())
        img_norm_cfg = dict(mean=float(np.array(mean_list).mean()), std=float(np.array(std_list).mean()))
    return img_norm_cfg

def PadImg(img, times=32):
    h, w = img.shape
    if not h % times == 0:
        img = np.pad(img, ((0, (h // times + 1) * times - h), (0, 0)), mode='constant')
    if not w % times == 0:
        img = np.pad(img, ((0, 0), (0, (w // times + 1) * times - w)), mode='constant')
    return img




