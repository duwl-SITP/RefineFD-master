import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath
from torch.nn.modules.utils import _pair as to_2tuple

import sys
sys.path.append("./models")
from fusion import AlignedModule
from models.vig import GraphLayer
from msa_rep import conv_bn, conv_bn_act, RepMBModule
from models.point_sample import point_sample, calculate_uncertainty, \
                                get_uncertain_point_coords_with_randomness, get_uncertain_point_coords_on_grid

import torchsummary
import logging
import copy

logger = logging.getLogger()

class BlockStar(nn.Module):
    def __init__(self, cfg, inp, oup, mlp_ratio=3, drop_path=0.):
        super().__init__()
        self.identity = inp == oup
        self.dwconv = RepMBModule(cfg, inp, groups=inp)
        self.act1 = nn.ReLU6()
        self.f1 = conv_bn(inp, mlp_ratio * inp, 1, 1, 0)
        self.f2 = conv_bn(mlp_ratio * inp,  oup, 1, 1, 0)
        self.act2 = nn.ReLU6()
        self.dwconv2 = RepMBModule(cfg, oup, groups=oup)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.act1(self.dwconv(x))
        x = self.f1(x)
        x = self.act2(self.f2(x))
        x = self.dwconv2(x)
        if self.identity:
            return input + self.drop_path(x)
        else:
            return x

class StemConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(StemConv, self).__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=(3, 3), stride=1, padding=(1, 1)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.proj(x)
        return x

class MSCAN(nn.Module):
    def __init__(self,
                 cfg,
                 in_chans,
                 embed_dims=[32, 64, 128, 256],
                 depths=[3, 4, 6, 3],
                 num_stages=4):
        super(MSCAN, self).__init__()
        self.in_chans = in_chans
        self.depths = depths
        self.num_stages = num_stages
        cur = 0

        for i in range(num_stages):
            if i == 0:
                patch_embed = StemConv(self.in_chans, embed_dims[0])
                block = nn.ModuleList([BlockStar(cfg=cfg, inp=embed_dims[0], oup=embed_dims[0])
                                       for _ in range(depths[i])])
            else:
                patch_embed = nn.Sequential(
                            nn.MaxPool2d((2, 2))
                        )
                layers = []
                layers.append(BlockStar(cfg=cfg, inp=embed_dims[i-1], oup=embed_dims[i]))
                layers.extend([
                    BlockStar(cfg=cfg, inp=embed_dims[i], oup=embed_dims[i]) for _ in range(depths[i]-1)
                ])
                block = nn.ModuleList(layers)

            cur += depths[i]

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)

    def forward(self, x):
        outs = []

        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")

            x = patch_embed(x)
            for blk in block:
                x = blk(x)
            outs.append(x)

        return outs

class DecoderStage(nn.Module):
  def __init__(self, cfg, inc, ouc):
    super(DecoderStage, self).__init__()
    self.proj = nn.Conv2d(ouc, inc, 1, 1, 0)
    self.up = AlignedModule(inc, inc)
    self.decoder = nn.Sequential(
        nn.Conv2d(inc+ouc, ouc, 1, 1, 0),
        BlockStar(cfg, inp=ouc, oup=ouc),
        BlockStar(cfg, inp=ouc, oup=ouc)
    ) 
    
  def forward(self, x1, x2):
    x1 = self.up([self.proj(x2), x1])
    x1 = torch.cat((x2, x1), dim=1)
    out = self.decoder(x1)
    return out

class SegmentHead(nn.Module):
    def __init__(self, in_channels, n_classes=2):
        super(SegmentHead, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, n_classes, kernel_size=1)
        )
    def forward(self, x):
        x = self.conv(x)
        return x

class SegNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        embed_dims = cfg.MODEL.EMBED_DIMS
        n_classes = cfg.MODEL.NUM_CLASSES
        self.use_auxLoss = cfg.TRAIN.AUX_LOSS

        self.encoder = MSCAN(cfg=cfg, in_chans=cfg.MODEL.IN_CHANNELS,
                             embed_dims=cfg.MODEL.EMBED_DIMS,
                             depths=cfg.MODEL.DEPTHS, num_stages=len(cfg.MODEL.EMBED_DIMS))
        self.decoder_layer1 = DecoderStage(cfg=cfg, inc=embed_dims[3], ouc=embed_dims[2])
        self.decoder_layer2 = DecoderStage(cfg=cfg, inc=embed_dims[2], ouc=embed_dims[1],)
        self.decoder_layer3 = DecoderStage(cfg=cfg, inc=embed_dims[1], ouc=embed_dims[0])
        self.head = SegmentHead(in_channels=embed_dims[0], n_classes=n_classes)
        if self.use_auxLoss:
            self.head1 = SegmentHead(in_channels=embed_dims[1], n_classes=n_classes)
            self.head2 = SegmentHead(in_channels=embed_dims[2], n_classes=n_classes)
            self.head3 = SegmentHead(in_channels=embed_dims[3], n_classes=n_classes)

    def forward(self, x):
        encoder_out = self.encoder(x)
        x1, x2, x3, x4 = encoder_out[0], encoder_out[1], encoder_out[2], encoder_out[3]
        d1 = self.decoder_layer1(x4, x3)
        d2 = self.decoder_layer2(d1, x2)
        d3 = self.decoder_layer3(d2, x1)
        out = self.head(d3)

        if self.use_auxLoss:
            out1 = self.head1(d2)
            out2 = self.head2(d1)
            out3 = self.head3(x4)

            out1 = F.interpolate(out1, scale_factor=2, mode='bilinear', align_corners=True)
            out2 = F.interpolate(out2, scale_factor=4, mode='bilinear', align_corners=True)
            out3 = F.interpolate(out3, scale_factor=8, mode='bilinear', align_corners=True)
            return out, out1, out2, out3, d3, d2, d1
        else:
            return out, d3, d2, d1

class RefineFD(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_dims = cfg.MODEL.EMBED_DIMS
        self.n_classes = cfg.MODEL.NUM_CLASSES
        self.freeze = cfg.MODEL.FREEZE
        self.use_auxLoss = cfg.TRAIN.AUX_LOSS

        self.seg_model = SegNet(cfg)
        self.graph_model = GraphLayer(n_filters=self.embed_dims[0] + self.n_classes)
        self.init_weights()

    def forward(self, x):
        if self.use_auxLoss:
            out, out1, out2, out3, d3, d2, d1 = self.seg_model(x)
        else:
            out, d3, d2, d1 = self.seg_model(x)

        if self.freeze:
            prob = torch.sigmoid(out)
            if self.training:
                with torch.no_grad():
                    point_coords = get_uncertain_point_coords_with_randomness(prob,
                                                                             num_points=200,
                                                                             importance_sample_ratio=0.7)
                coarse_features = point_sample(prob, point_coords, align_corners=False)

                fine_grained_features = point_sample(d3, point_coords, align_corners=False)
                point_logits = self.graph_model(
                    torch.concat(
                        [fine_grained_features, coarse_features],
                        dim=1)
                )
                return torch.sigmoid(out), torch.sigmoid(point_logits), point_coords
            else:
                uncertainty_map = calculate_uncertainty(prob)
                point_indices, point_coords = get_uncertain_point_coords_on_grid(uncertainty_map, 100)
                coarse_features = point_sample(prob, point_coords, align_corners=False)

                fine_grained_features = point_sample(d3, point_coords, align_corners=False)
                point_logits = self.graph_model(
                    torch.concat(
                        [fine_grained_features, coarse_features],
                        dim=1)
                )
                N, C, H, W = out.shape
                point_indices = point_indices.unsqueeze(1).expand(-1, C, -1)
                sem_seg_logits = (
                    out.reshape(N, C, H * W)
                    .scatter_(2, point_indices, point_logits)
                    .view(N, C, H, W)
                )
                return torch.sigmoid(sem_seg_logits)
        else:
            if not self.training or not self.use_auxLoss:
                return torch.sigmoid(out)
            elif self.use_auxLoss:
                return torch.sigmoid(out), torch.sigmoid(out1), torch.sigmoid(out2), torch.sigmoid(out3)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if not m.bias is None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                if not m.bias is None: nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.normal_(m.weight, 1.0, 0.02)
                if not m.bias is None: nn.init.constant_(m.bias, 0.0)

def model_convert(model:torch.nn.Module, save_path=None, do_copy=True):
    if do_copy:
        model = copy.deepcopy(model)
    for module in model.modules():
        if hasattr(module, 'switch_to_deploy'):
            module.switch_to_deploy()
    if save_path is not None:
        torch.save(model.state_dict(), save_path)
    return model