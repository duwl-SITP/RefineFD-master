# 2022.10.31-Changed for building ViG model
#            Huawei Technologies Co., Ltd. <foss@huawei.com>
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential as Seq
from gcn_lib import Grapher, act_layer

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.layers import DropPath

class FFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act='relu', drop_path=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Sequential(
            nn.Conv1d(in_features, hidden_features, 1, stride=1, padding=0),
            nn.BatchNorm1d(hidden_features),
        )
        self.act = act_layer(act)
        self.fc2 = nn.Sequential(
            nn.Conv1d(hidden_features, out_features, 1, stride=1, padding=0),
            nn.BatchNorm1d(out_features),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop_path(x) + shortcut
        return x

class GraphLayer(nn.Module):
    def __init__(self,
                 n_blocks=2,
                 n_filters=33,
                 k=9,
                 act='relu',
                 norm='batch',
                 bias=True,
                 epsilon=0.2,
                 use_stochastic=False,
                 conv='edge',
                 use_dilation=False,
                 drop_path=0.0,
                 n_classes=1,
                 dropout=0.0):
        super(GraphLayer, self).__init__()
        self.n_blocks = n_blocks
        dpr = torch.linspace(0, drop_path, self.n_blocks).tolist()
        num_knn = torch.linspace(k, 2 * k, self.n_blocks).int().tolist()
        max_dilation = 100 // max(num_knn)

        self.backbone = Seq(*[
            Seq(
                Grapher(n_filters, num_knn[i], min(i // 4 + 1, max_dilation) if use_dilation else 1,
                        conv, act, norm, bias, use_stochastic, epsilon, 1, drop_path=dpr[i]),
                FFN(n_filters, n_filters * 2, act=act, drop_path=dpr[i])
            ) for i in range(self.n_blocks)
        ])

        self.predictor = Seq(
            nn.Conv1d(n_filters, n_filters//2, 1, bias=True),
            nn.BatchNorm1d(n_filters//2),
            nn.ReLU(),
            nn.Conv1d(n_filters//2, n_classes, 1, bias=True)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        for i in range(self.n_blocks):
            x = self.backbone[i](x)

        return self.predictor(x).squeeze(-1).squeeze(-1)

