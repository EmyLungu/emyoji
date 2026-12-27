import torch

from emyoji.diffusion.schedule import DiffusionSchedule


@torch.no_grad()
def ddim_sample(
    model: torch.nn.Module,
    sched: DiffusionSchedule,
    shape: tuple[int, ...],
    steps: int = 50,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    model.eval()
    z = torch.randn(shape, device=device)
    timesteps = (
        torch.linspace(sched.T - 1, 0, steps, device=device).round().long()
    )

    for i, t in enumerate(timesteps):
        t_int = int(t.item())
        t_prev = int(timesteps[i + 1].item()) if i + 1 < len(timesteps) else -1
        t_batch = torch.full(
            (shape[0],), t_int, device=device, dtype=torch.long
        )

        eps = model(z, t_batch)
        alpha_t = sched.alphas_cumprod[t_int]
        alpha_prev = (
            sched.alphas_cumprod[t_prev]
            if t_prev >= 0
            else torch.tensor(1.0, device=device, dtype=alpha_t.dtype)
        )

        x0 = (z - (1.0 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
        z = alpha_prev.sqrt() * x0 + (1.0 - alpha_prev).sqrt() * eps

    return z
