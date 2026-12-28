from typing import Optional

import torch

from emyoji.diffusion.schedule import DiffusionSchedule


@torch.no_grad()
def ddim_sample(
    model: torch.nn.Module,
    sched: DiffusionSchedule,
    shape: tuple[int, ...],
    steps: int = 50,
    device: torch.device | str = "cpu",
    t_start: Optional[int] = None,
    x0_clip: Optional[float] = 10.0,
    generator: Optional[torch.Generator] = None,
    prediction: str = "epsilon",
) -> torch.Tensor:
    if prediction not in ("epsilon", "v"):
        raise ValueError(f"Unsupported prediction: {prediction}")
    model.eval()

    if t_start is None:
        valid = torch.nonzero(
            sched.alphas_cumprod >= 1e-3, as_tuple=False
        ).flatten()
        t_start = int(valid[-1].item())

    z = torch.randn(shape, device=device, generator=generator)
    timesteps = torch.linspace(t_start, 0, steps, device=device).round().long()

    for i, t in enumerate(timesteps):
        t_int = int(t.item())
        t_prev = int(timesteps[i + 1].item()) if i + 1 < len(timesteps) else -1
        t_batch = torch.full(
            (shape[0],), t_int, device=device, dtype=torch.long
        )

        out = model(z, t_batch)
        sqrt_ac_t = sched.sqrt_alphas_cumprod[t_int]
        sqrt_1m_t = sched.sqrt_one_minus_alphas_cumprod[t_int]

        if prediction == "epsilon":
            eps = out
            x0 = (z - sqrt_1m_t * eps) / sqrt_ac_t
        else:
            # v = sqrt(alpha_bar) * eps - sqrt(1 - alpha_bar) * x0
            x0 = sqrt_ac_t * z - sqrt_1m_t * out
            eps = sqrt_1m_t * z + sqrt_ac_t * out

        alpha_prev = (
            sched.alphas_cumprod[t_prev]
            if t_prev >= 0
            else torch.tensor(1.0, device=device, dtype=torch.float32)
        )

        if x0_clip is not None:
            x0 = x0.clamp(-x0_clip, x0_clip)
        z = alpha_prev.sqrt() * x0 + (1.0 - alpha_prev).sqrt() * eps

    return z
