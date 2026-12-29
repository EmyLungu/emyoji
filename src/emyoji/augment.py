import math

import torch
from torch.nn import functional as F


def random_affine_batch(
    x: torch.Tensor,
    generator: torch.Generator,
    max_shift_px: float,
    max_scale: float,
    max_rot_deg: float,
    flip_prob: float,
) -> torch.Tensor:
    b, _, h, w = x.shape
    gen_device = generator.device

    angle = (
        torch.rand(b, generator=generator, device=gen_device) * 2.0 - 1.0
    ) * (max_rot_deg * math.pi / 180.0)
    scale = (
        1.0
        + (torch.rand(b, generator=generator, device=gen_device) * 2.0 - 1.0)
        * max_scale
    )
    tx = (
        torch.rand(b, generator=generator, device=gen_device) * 2.0 - 1.0
    ) * (2.0 * max_shift_px / w)
    ty = (
        torch.rand(b, generator=generator, device=gen_device) * 2.0 - 1.0
    ) * (2.0 * max_shift_px / h)
    flip = torch.where(
        torch.rand(b, generator=generator, device=gen_device) < flip_prob,
        torch.tensor(-1.0, device=gen_device),
        torch.tensor(1.0, device=gen_device),
    )

    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale

    theta = torch.zeros(b, 2, 3, dtype=x.dtype, device=gen_device)
    theta[:, 0, 0] = cos * flip
    theta[:, 0, 1] = -sin
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin * flip
    theta[:, 1, 1] = cos
    theta[:, 1, 2] = ty
    theta = theta.to(x.device)

    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    warped = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    ones = torch.ones(b, 1, h, w, device=x.device, dtype=x.dtype)
    valid = F.grid_sample(
        ones, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return warped + (1.0 - valid) * 1.0
