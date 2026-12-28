import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from emyoji.diffusion.sampling import ddim_sample
from emyoji.diffusion.schedule import DiffusionSchedule, q_sample, v_target
from emyoji.models.ae import Autoencoder
from emyoji.models.unet import SmallUNet

SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_ae(path: str | Path, device: str) -> Autoencoder:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = Autoencoder(
        in_channels=cfg["in_channels"],
        base=cfg["base"],
        latent_channels=cfg["latent_channels"],
        downsample=cfg["downsample"],
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model


@torch.no_grad()
def save_latent_grid(
    z_norm: torch.Tensor,
    ae: Autoencoder,
    mean: torch.Tensor,
    std: torch.Tensor,
    path: Path,
    device: str,
    cols: int = 4,
    n: int = 16,
) -> None:
    n = min(n, z_norm.shape[0])
    z = z_norm[:n].to(device)
    mean_b = mean.to(device).view(1, -1, 1, 1)
    std_b = std.to(device).view(1, -1, 1, 1)
    x = ae.decode(z * std_b + mean_b).clamp(-1, 1).cpu()
    x = ((x + 1.0) * 127.5).round().byte()

    tile = 64 * 2
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
    for i in range(n):
        im = Image.fromarray(x[i].permute(1, 2, 0).numpy()).resize(
            (tile, tile), Image.Resampling.LANCZOS
        )
        sheet.paste(im, ((i % cols) * tile, (i // cols) * tile))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--latents", default="outputs/latents/latents_train.pt"
    )
    parser.add_argument(
        "--latent-stats", default="outputs/latents/latent_stats.pt"
    )
    parser.add_argument("--ae-ckpt", default="outputs/ae16/ae_best.pt")
    parser.add_argument("--out-dir", default="outputs/diffusion")
    parser.add_argument("--subset", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--prediction", choices=("epsilon", "v"), default="v")
    parser.add_argument("--base", type=int, default=96)
    parser.add_argument(
        "--attn-resolutions", type=int, nargs="*", default=[8, 4]
    )
    parser.add_argument("--loss-threshold", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    latents_all = torch.load(
        args.latents, map_location="cpu", weights_only=True
    )
    assert latents_all.ndim == 4 and latents_all.shape[1:] == (
        4,
        16,
        16,
    ), latents_all.shape
    stats = torch.load(
        args.latent_stats, map_location="cpu", weights_only=True
    )
    mean, std = stats["mean"], stats["std"]

    ae = load_ae(args.ae_ckpt, device)

    n_sub = min(args.subset, latents_all.shape[0])
    perm = torch.randperm(latents_all.shape[0])[:n_sub]
    z_data = latents_all[perm].float().to(device)
    batch = z_data.shape[0]

    sched = DiffusionSchedule.cosine(T=1000).to(device)
    attn_resolutions = tuple(args.attn_resolutions)
    model = SmallUNet(
        in_channels=4,
        out_channels=4,
        base=args.base,
        time_dim=512,
        attn_resolutions=attn_resolutions,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=1e-5
    )

    save_latent_grid(
        z_data[:16], ae, mean, std, out_dir / "overfit_targets.png", device
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} | params={n_params:,} | subset={batch} | "
        f"steps={args.steps} | lr={args.lr}",
        flush=True,
    )

    t0 = time.time()
    loss_ema = None
    model.train()
    for step in range(1, args.steps + 1):
        noise = torch.randn_like(z_data)
        t = torch.randint(0, sched.T, (batch,), device=device)
        z_t = q_sample(z_data, t, noise, sched)

        out = model(z_t, t)
        target = (
            noise
            if args.prediction == "epsilon"
            else v_target(z_data, noise, t, sched)
        )
        loss = F.mse_loss(out, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite diffusion loss at step {step}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr_sched.step()

        loss_ema = (
            loss.item()
            if loss_ema is None
            else 0.95 * loss_ema + 0.05 * loss.item()
        )

        if step == 1 or step % 250 == 0 or step == args.steps:
            print(
                f"step {step:5d}/{args.steps} | loss {loss.item():.4f} | "
                f"ema {loss_ema:.4f} | lr {opt.param_groups[0]['lr']:.2e} | "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )

    model.eval()
    z_gen = ddim_sample(
        model,
        sched,
        (16, 4, 16, 16),
        steps=args.sample_steps,
        device=device,
        prediction=args.prediction,
    )
    save_latent_grid(
        z_gen, ae, mean, std, out_dir / "overfit_samples.png", device
    )

    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "in_channels": 4,
                "out_channels": 4,
                "base": args.base,
                "time_dim": 512,
                "attn_resolutions": list(attn_resolutions),
            },
            "prediction": args.prediction,
            "steps": args.steps,
            "loss_ema": loss_ema,
        },
        out_dir / "overfit_unet.pt",
    )

    assert loss_ema is not None
    final_loss_ema = float(loss_ema)
    passed = final_loss_ema < args.loss_threshold

    summary = {
        "params": n_params,
        "subset": batch,
        "steps": args.steps,
        "final_loss_ema": round(final_loss_ema, 5),
        "loss_threshold": args.loss_threshold,
        "sample_steps": args.sample_steps,
        "seconds": round(time.time() - t0, 1),
        "targets_grid": str(out_dir / "overfit_targets.png"),
        "samples_grid": str(out_dir / "overfit_samples.png"),
    }
    (out_dir / "overfit_diffusion.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))
    print("OVERFIT DIFFUSION GATE:", "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
