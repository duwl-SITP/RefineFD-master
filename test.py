import os
import sys
import argparse
import time
import logging
import torch
import numpy as np
from tqdm import tqdm
from dataset import *
from torchvision import transforms
from torch.utils.data import DataLoader
from config.config import get_test_config
from models.msa_unet import RefineFD, model_convert
from logger import setup_logger
from metrics import *

def main(cfg):
    device = torch.device(cfg.TRAIN.DEVICE if torch.cuda.is_available() else "cpu")
    if not os.path.exists(cfg.DATA.SAVE_DIR + '_' + cfg.DATA.DATASET_NAME):
        os.makedirs(cfg.DATA.SAVE_DIR + '_' + cfg.DATA.DATASET_NAME)

    # dataset
    data_path = cfg.DATA.DATASET_PATH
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
        if cfg.MODEL.DEPLOY:
            model = model_convert(model)
        print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
        print("\nFail To Load Key:", str(no_load_key)[:2000], "……\nFail To Load Key num:", len(no_load_key))

    iou_metric = SigmoidMetric()
    nIoU_metric = SamplewiseSigmoidMetric()
    eval_05 = PD_FA()
    iou_metric.reset()
    nIoU_metric.reset()

    model.eval()
    test_loader = tqdm(test_loader, file=sys.stdout)

    total_time = 0.0
    num_images = 0

    with torch.no_grad():
        for step, (img, gt_mask, size, img_dir) in enumerate(test_loader):
            images = img
            labels = gt_mask

            start_time = time.time()
            logits = model(images.to(device))
            torch.cuda.synchronize()
            end_time = time.time()

            inference_time = (end_time - start_time) * 1000
            total_time += inference_time
            num_images += 1

            logits = logits[:, :, :size[0], :size[1]]
            labels = labels[:, :, :size[0], :size[1]]

            iou_metric.update((logits > cfg.MODEL.THRESHOLD).cpu(), labels.cpu())
            nIoU_metric.update((logits > cfg.MODEL.THRESHOLD).cpu(), labels.cpu())
            eval_05.update((logits[0, 0, :, :] > cfg.MODEL.THRESHOLD).cpu(), labels[0, 0, :, :].cpu(), size)

            pixAcc, IoU = iou_metric.get()
            _, nIoU = nIoU_metric.get()
            results2 = eval_05.get()

            binary_mask = (logits[0, 0, :, :] > cfg.MODEL.THRESHOLD).float()
            img_save = transforms.ToPILImage()(binary_mask.cpu())
            img_save.save(cfg.DATA.SAVE_DIR + '_' + cfg.DATA.DATASET_NAME + '/' + img_dir[0] + '.png')
            test_loader.desc = "[pixAcc: {:4f}, IoU: {:.4f}, nIoU: {:.4f}]".format(pixAcc, IoU, nIoU)

    avg_time = total_time / num_images if num_images > 0 else 0
    fps = 1000.0 / avg_time if avg_time > 0 else 0

    logger.info('mIoU: %.4f | nIoU: %.4f | Pd: %.4f| Fa: %.4f'
          % (IoU * 100, nIoU * 100, results2[0] * 100, results2[1] * 1e+6))
    logger.info(f"Average Inference Time: {avg_time:.3f} ms/image | FPS: {fps:.2f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default='./datasets/')
    parser.add_argument("--dataset_name", default='SIRST-v1', type=str)
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--weight', type=str,
                        default=r'weights\2025_09_02_20_09_47_best_niou_model.pth',
                        help='initial weights path')
    parser.add_argument('--device', default='cuda:0', help='device id (i.e. 0 or 0,1 or cpu)')
    parser.add_argument('--logs_dir', type=str, default='logs', help='logs dir')
    parser.add_argument('--freeze', type=bool, default=True, help='freeze SegNet')
    parser.add_argument('--deploy', type=bool, default=True, help='deploy Network')

    args, unparsed = parser.parse_known_args()
    cfg = get_test_config(args)
    if not os.path.exists(args.logs_dir):
        os.mkdir(args.logs_dir)
    setup_logger(args.logs_dir)
    logger = logging.getLogger()
    logger.info('Parsed arguments:')
    logger.info(cfg.dump())

    main(cfg)
