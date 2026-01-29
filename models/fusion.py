"""
File name: fusion.py
Created on: Thu Dec 19, 2024 15:40:51
Author: duwl
Description:
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class CoordAtt(nn.Module):
    # Reference: https://github.com/houqb/CoordAttention/blob/main/coordatt.py
    def __init__(self, inp, oup, groups=6):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // groups)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv3 = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.relu = h_swish()

    def forward(self, x):
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.relu(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        x_h = self.conv2(x_h).sigmoid()
        x_w = self.conv3(x_w).sigmoid()
        x_h = x_h.expand(-1, -1, h, w)
        x_w = x_w.expand(-1, -1, h, w)

        return x_w * x_h

class AlignedModule(nn.Module):
    def __init__(self, inplane, outplane):
        super(AlignedModule, self).__init__()
        self.delta_gen1 = nn.Sequential(
            nn.Conv2d(inplane * 2, outplane, kernel_size=1, bias=False),
            nn.BatchNorm2d(outplane),
            nn.Conv2d(outplane, 2, kernel_size=3, padding=1, bias=False)
        )

        self.delta_gen2 = nn.Sequential(
            nn.Conv2d(inplane * 2, outplane, kernel_size=1, bias=False),
            nn.BatchNorm2d(outplane),
            nn.Conv2d(outplane, 2, kernel_size=3, padding=1, bias=False)
        )

        self.gate1 = CoordAtt(outplane, outplane)
        self.gate2 = nn.Sequential(
            nn.Conv2d(outplane, outplane, 1, 1, 0),
            nn.BatchNorm2d(outplane),
            nn.ReLU(),

            nn.Conv2d(outplane, outplane, 1, 1, 0),
            nn.BatchNorm2d(outplane),
            nn.Sigmoid(),
        )
        self.post = nn.Sequential(
            nn.Conv2d(outplane, outplane, 1, 1, 0),
            nn.BatchNorm2d(outplane),
            nn.ReLU(inplace=True)
        )

    def bilinear_interpolate_torch_gridsample(self, input, size, delta=0):
    # Reference: https://github.com/speedinghzl/AlignSeg/blob/master/networks/alignseg.py
        out_h, out_w = size
        n, c, h, w = input.shape
        s = 1.0
        norm = torch.tensor([[[[w / s, h / s]]]]).type_as(input).to(input.device)
        w_list = torch.linspace(-1.0, 1.0, out_w).repeat(out_h, 1)
        h_list = torch.linspace(-1.0, 1.0, out_h).view(-1, 1).repeat(1, out_w)
        grid = torch.cat((w_list.unsqueeze(2), h_list.unsqueeze(2)), 2)
        grid = grid.repeat(n, 1, 1, 1).type_as(input).to(input.device)
        grid = grid + delta.permute(0, 2, 3, 1) / norm

        output = F.grid_sample(input, grid, align_corners=True)
        return output

    def forward(self, x):
        low_stage, high_stage = x
        h, w = low_stage.size(2), low_stage.size(3)
        high_stage = F.interpolate(input=high_stage, size=(h, w), mode='bilinear', align_corners=True)

        concat = torch.cat((low_stage, high_stage), 1)
        delta1 = self.delta_gen1(concat)
        delta2 = self.delta_gen2(concat)
        high_stage = self.bilinear_interpolate_torch_gridsample(high_stage, (h, w), delta1)
        low_stage = self.bilinear_interpolate_torch_gridsample(low_stage, (h, w), delta2)

        hg = 2*self.gate1(high_stage) # coordAttn Top-down
        lg = self.gate2(low_stage)    # bottom-up
        high_stage = torch.mul(high_stage, lg) + torch.mul(low_stage, hg)
        high_stage = self.post(high_stage)
        return high_stage



