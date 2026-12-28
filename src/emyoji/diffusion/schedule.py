import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DiffusionSchedule:
    T: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor

    @classmethod
    def cosine(cls, T: int = 1000, s: float = 0.008) -> "DiffusionSchedule":
        steps = T + 1
        x = torch.linspace(0, T, steps, dtype=torch.float64)
        ac = torch.cos(((x / T) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
        ac = ac / ac[0]

        betas = 1.0 - (ac[1:] / ac[:-1])
        betas = betas.clamp(0.0, 0.999).float()

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas.double(), dim=0).float()

        return cls(
            T=T,
            betas=betas,
            alphas=alphas,
            alphas_cumprod=alphas_cumprod,
            sqrt_alphas_cumprod=alphas_cumprod.sqrt(),
            sqrt_one_minus_alphas_cumprod=(1.0 - alphas_cumprod).sqrt(),
        )

    def to(self, device: torch.device | str) -> "DiffusionSchedule":
        return DiffusionSchedule(
            T=self.T,
            betas=self.betas.to(device),
            alphas=self.alphas.to(device),
            alphas_cumprod=self.alphas_cumprod.to(device),
            sqrt_alphas_cumprod=self.sqrt_alphas_cumprod.to(device),
            sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod.to(
                device
            ),
        )


def q_sample(
    z0: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
    sched: DiffusionSchedule,
) -> torch.Tensor:
    sqrt_ac = sched.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_1m = sched.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_ac * z0 + sqrt_1m * noise


def v_target(
    z0: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    sched: DiffusionSchedule,
) -> torch.Tensor:
    sqrt_ac = sched.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_1m = sched.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_ac * noise - sqrt_1m * z0
