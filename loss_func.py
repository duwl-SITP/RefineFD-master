import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger()

def get_loss_function(cfg):
    if cfg.TRAIN.LOSS is None:
        logger.info("Using default cross entropy loss")
        return nn.BCELoss(reduction='mean')
    else:
        if cfg.TRAIN.LOSS == 'CE':
            criterion = nn.BCELoss(reduction='mean')
        elif cfg.TRAIN.LOSS == 'Focal':
            criterion = FocalLoss()
        elif cfg.TRAIN.LOSS == 'Dice':
            criterion = DiceLoss()
        elif cfg.TRAIN.LOSS == 'SoftIoU':
            criterion = SoftIoULoss()
        elif cfg.TRAIN.LOSS == 'RecallCE':
            criterion = RecallCrossEntropy()
        else:
            raise NotImplementedError
        return criterion

class FocalLoss(torch.nn.Module):
    def __init__(self, num_classes=2, alpha=0.5, gamma=2):
        super(FocalLoss, self).__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, target):
        n, c, h, w = inputs.size()
        nt, ht, wt = target.size()
        assert h == ht and w == wt, "input shape doesn't match target"
        # if h != ht and w != wt:
        #     inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)
    
        temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
        temp_target = target.view(-1)
    
        logpt  = -nn.CrossEntropyLoss(ignore_index=self.num_classes, reduction='none')(temp_inputs, temp_target)
        pt = torch.exp(logpt)
        if self.alpha is not None:
            logpt *= self.alpha
        loss = -((1 - pt) ** self.gamma) * logpt
        loss = loss.mean()
        return loss

class DiceLoss(torch.nn.Module):
    def __init__(self, beta=1, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, target):
        n, c, h, w = inputs.size()
        nt, ht, wt = target.size()
        assert h == ht and w == wt, "input shape doesn't match target"
        # if h != ht and w != wt:
        #     inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)
    
        temp_inputs = torch.softmax(inputs, dim=1)[:, 1, :, :]
        temp_inputs = temp_inputs.view(n, 1, -1).squeeze(1)
        temp_target = target.view(n, -1)
    
        tp = (temp_inputs * temp_target).sum()
        fp = temp_inputs.sum() - tp
        fn = temp_target.sum() - tp
    
        score = ((1 + self.beta ** 2) * tp + self.smooth) / ((1 + self.beta ** 2) * tp + self.beta ** 2 * fn + fp + self.smooth)
        dice_loss = 1 - torch.mean(score)
        return dice_loss

class SoftIoULoss(nn.Module):
    def __init__(self):
        super(SoftIoULoss, self).__init__()
    def forward(self, preds, gt_masks):
        if isinstance(preds, list) or isinstance(preds, tuple):
            loss_total = 0
            for i in range(len(preds)):
                pred = preds[i]
                smooth = 1
                intersection = pred * gt_masks
                loss = (intersection.sum() + smooth) / (pred.sum() + gt_masks.sum() -intersection.sum() + smooth)
                loss = 1 - loss.mean()
                loss_total = loss_total + loss
            return loss_total / len(preds)
        else:
            pred = preds
            smooth = 1
            intersection = pred * gt_masks
            loss = (intersection.sum() + smooth) / (pred.sum() + gt_masks.sum() -intersection.sum() + smooth)
            loss = 1 - loss.mean()
            return loss

class RecallCrossEntropy(torch.nn.Module):
    def __init__(self, num_classes=2):
        super(RecallCrossEntropy, self).__init__()
        self.num_classes = num_classes

    def forward(self, inputs, target):
        pred = inputs.argmax(1)
        idex = (pred != target).view(-1)
    
        gt_counter = torch.ones((self.num_classes,)).cuda()
        gt_idx, gt_count = torch.unique(target, return_counts=True)
        gt_counter[gt_idx] = gt_count.float()
    
        fn_counter = torch.ones((self.num_classes,)).cuda()
        fn = target.view(-1)[idex]
        fn_idx, fn_count = torch.unique(fn, return_counts=True)
        fn_counter[fn_idx] = fn_count.float()
    
        weight = fn_counter / gt_counter
    
        CE = F.cross_entropy(input, target, reduction='none')
        loss = weight[target] * CE
        return loss.mean()
