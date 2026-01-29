"""
File name: point_sample.py
Created on: Mon Jan 27, 2025 16:53:27
Author: duwl
Description:
"""
import torch
import torch.nn.functional as F

def calculate_uncertainty(sem_seg_logits):
    """
    For each location of the prediction `sem_seg_logits` we estimate uncerainty as the
        difference between top first and top second predicted logits.

    Args:
        mask_logits (Tensor): A tensor of shape (N, C, ...), where N is the minibatch size and
            C is the number of foreground classes. The values are logits.

    Returns:
        scores (Tensor): A tensor of shape (N, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    return -torch.abs((sem_seg_logits[:, 0] - 0.5)).unsqueeze(1)

def point_sample(input, point_coords, **kwargs):
    add_dim = False
    if point_coords.dim() == 3:
        add_dim = True
        point_coords = point_coords.unsqueeze(2)
    output = F.grid_sample(input, 2.0 * point_coords - 1.0, **kwargs)
    if add_dim:
        output = output.squeeze(3)
    return output

def get_uncertain_point_coords_with_randomness(
    coarse_logits, num_points, importance_sample_ratio
):
    assert importance_sample_ratio <= 1 and importance_sample_ratio >= 0
    B = coarse_logits.shape[0]
    num_uncertain_points = int(num_points * importance_sample_ratio)
    num_random_points = num_points - num_uncertain_points

    R, _, H, W = coarse_logits.shape
    h_step = 1.0 / float(H)
    w_step = 1.0 / float(W)
    uncertainty_map = calculate_uncertainty(coarse_logits)
    point_indices = torch.topk(uncertainty_map.view(R, H * W), k=num_uncertain_points, dim=1)[1]
    point_coords = torch.zeros(R, num_uncertain_points, 2, dtype=torch.float, device=coarse_logits.device)
    point_coords[:, :, 0] = w_step / 2.0 + (point_indices % W).to(torch.float) * w_step
    point_coords[:, :, 1] = h_step / 2.0 + (point_indices // W).to(torch.float) * h_step

    if num_random_points > 0:
        point_coords = torch.cat(
            [
                point_coords,
                torch.rand(B, num_random_points, 2, device=coarse_logits.device),
            ],
            dim=1,
        )
    return point_coords

def get_uncertain_point_coords_on_grid(uncertainty_map, num_points):
    """
    Find `num_points` most uncertain points from `uncertainty_map` grid.

    Args:
        uncertainty_map (Tensor): A tensor of shape (N, 1, H, W) that contains uncertainty
            values for a set of points on a regular H x W grid.
        num_points (int): The number of points P to select.

    Returns:
        point_indices (Tensor): A tensor of shape (N, P) that contains indices from
            [0, H x W) of the most uncertain points.
        point_coords (Tensor): A tensor of shape (N, P, 2) that contains [0, 1] x [0, 1] normalized
            coordinates of the most uncertain points from the H x W grid.
    """
    R, _, H, W = uncertainty_map.shape
    h_step = 1.0 / float(H)
    w_step = 1.0 / float(W)

    num_points = min(H * W, num_points)
    point_indices = torch.topk(uncertainty_map.view(R, H * W), k=num_points, dim=1)[1]
    point_coords = torch.zeros(R, num_points, 2, dtype=torch.float, device=uncertainty_map.device)
    point_coords[:, :, 0] = w_step / 2.0 + (point_indices % W).to(torch.float) * w_step
    point_coords[:, :, 1] = h_step / 2.0 + (point_indices // W).to(torch.float) * h_step
    return point_indices, point_coords





