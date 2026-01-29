import argparse
import os
import time
from thop import profile
import torch
import math

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from config.config import get_test_config
from models.msa_unet import SegNet, RefineFD, model_convert

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_path', type=str, default='../../datasets/')
parser.add_argument("--dataset_name", default='SIRST-v1', type=str)
parser.add_argument('--num_classes', type=int, default=1)
parser.add_argument('--weight', type=str, default='None', help='initial weights path')
parser.add_argument('--device', default='cuda:0', help='device id (i.e. 0 or 0,1 or cpu)')
parser.add_argument('--freeze', type=bool, default=True, help='freeze SegNet')

args, unparsed = parser.parse_known_args()
cfg = get_test_config(args)

def cal_knn(batch_size, num_points, feature_dim, k_neighbors):
    normalize_flops = 2 * batch_size * feature_dim * num_points
    pairwise_distance_flops = 2 * batch_size * num_points * num_points * feature_dim
    topk_flops = batch_size * num_points * math.log2(k_neighbors)

    total_flops = pairwise_distance_flops + topk_flops + normalize_flops

    print(f"Pairwise distance FLOPs: {pairwise_distance_flops / 1e6:.2f} MFLOPs")
    print(f"TopK search FLOPs:       {topk_flops:.2f} FLOPs")
    print(f"Total approx KNN FLOPs:  {total_flops / 1e6:.2f} MFLOPs")
    return total_flops

if __name__ == '__main__':
    input_img = torch.rand(1, 1, 256, 256).cuda()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = RefineFD(cfg).to(device)
    net = model_convert(net)
    flops, params = profile(net, inputs=(input_img,))
    knn_flops = cal_knn(batch_size=1, num_points=100, feature_dim=33, k_neighbors=9)
    flops = flops + 2*knn_flops
    print('Params: %2fM' % (params / 1e6))
    print('FLOPs: %2fGFLOPs' % (flops / 1e9))

