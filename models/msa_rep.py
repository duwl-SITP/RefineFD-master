import torch
import torch.nn as nn
import numpy as np
from torch import Tensor

def conv_bn(in_channels, out_channels, kernel_size, stride, padding, groups=1):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                        kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False))
    result.add_module('bn', nn.BatchNorm2d(out_channels))
    return result

def conv_bn_act(in_channels, out_channels, kernel_size, stride, padding, groups=1):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                        kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False))
    result.add_module('bn', nn.BatchNorm2d(out_channels))
    result.add_module('act', nn.ReLU())
    return result

class RepMBModule(nn.Module):
    def __init__(self, cfg, dim, groups=1):
        super().__init__()
        self.dim = dim
        self.groups = groups
        self.branch_num = cfg.MODEL.BRANCH_NUM

        if cfg.MODEL.CAL_DEPLOY_PARAM:
            self.reparam_conv = nn.Conv2d(in_channels=self.dim, out_channels=self.dim,\
                                         kernel_size=4*(self.branch_num-2)+3, stride=1,\
                                         padding=2*(cfg.MODEL.BRANCH_NUM-2)+1, groups=self.groups,\
                                         bias=True)
        else:
            self.conv = nn.ModuleList([])
            for i in range(self.branch_num-1):
                self.conv.append(conv_bn(self.dim, self.dim, kernel_size=4*i+3,\
                                         stride=1, padding=2*i+1, groups=self.groups))
            self.conv.append(nn.BatchNorm2d(num_features=dim))

    def forward(self, x):
        if hasattr(self, 'reparam_conv'):
            return self.reparam_conv(x)
        # SegNeXt
        return self.conv[0](x) + self.conv[1](x) + self.conv[2](x) + self.conv[3](x)

    def get_equivalent_kernel_bias(self):
        kernel1, bias1   = self._fuse_bn_tensor(self.conv[0])
        kernel2, bias2   = self._fuse_bn_tensor(self.conv[1])
        kernel3, bias3   = self._fuse_bn_tensor(self.conv[2])
        kernelid, biasid = self._fuse_bn_tensor(self.conv[3])
        return kernel3 + self._pad_tensor(kernel2, kernel3.shape[-1]) \
                + self._pad_tensor(kernel1, kernel3.shape[-1]) \
                + self._pad_tensor(kernelid, kernel3.shape[-1]), \
               bias3 + bias2 + bias1 + biasid

    def _pad_tensor(self, in_kernel, out_kernel_size):
        if in_kernel is None:
            return 0
        else: 
            in_kernel_size = in_kernel.shape[-1]
            delta_size = int((out_kernel_size - in_kernel_size) / 2)
            return torch.nn.functional.pad(in_kernel, (delta_size, delta_size,\
                                                       delta_size, delta_size))

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            kernel       = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var  = branch.bn.running_var
            gamma        = branch.bn.weight
            beta         = branch.bn.bias
            eps          = branch.bn.eps
        else:
            assert isinstance(branch, nn.BatchNorm2d)
            if not hasattr(self, 'id_tensor'):
                input_dim = self.dim // self.groups
                kernel_value = np.zeros((self.dim, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.dim):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel          = self.id_tensor
            running_mean    = branch.running_mean
            running_var     = branch.running_var
            gamma           = branch.weight
            beta            = branch.bias
            eps             = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def switch_to_deploy(self):
        if hasattr(self, 'reparam_conv'):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam_conv = nn.Conv2d(in_channels=self.dim, out_channels=self.dim,\
                                     kernel_size=self.conv[-2].conv.kernel_size, stride=self.conv[-2].conv.stride,\
                                     padding=self.conv[-2].conv.padding, dilation=self.conv[-2].conv.dilation,\
                                     groups=self.conv[-2].conv.groups, bias=True)
        self.reparam_conv.weight.data = kernel
        self.reparam_conv.bias.data = bias
        self.__delattr__('conv')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True
