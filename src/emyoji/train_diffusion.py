import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from emyoji.data import EmojiDataset
from emyoji.diffusion.sampling import ddim_sample
from emyoji.diffusion.schedule import DiffusionSchedule, q_sample, v_target
from emyoji.models.ae import Autoencoder
from emyoji.models.unet import SmallUNet
from emyoji.augment import random_affine_batch

SEED = 42
LATENT_SHAPE = (4, 16, 16)
LATENT_DIM = 4 * 16 * 16
UNET_CONFIG = {
    "in_channels": 4,
    "out_channels": 4,
    "base": 96,
    "time_dim": 512,
    "attn_resolutions": (16, 8, 4),
    "dropout": 0.05,
    "blocks_per_level": 2,
    "film": True,
}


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
def update_ema(
    ema_model: torch.nn.Module,
    model: torch.nn.Module,
    decay: float,
) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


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


@torch.no_grad()
def sample_fixed(
    model: torch.nn.Module,
    sched: DiffusionSchedule,
    device: str,
    num_samples: int,
    steps: int,
    seed: int,
    prediction: str = "epsilon",
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return ddim_sample(
        model,
        sched,
        (num_samples, *LATENT_SHAPE),
        steps=steps,
        device=device,
        generator=generator,
        prediction=prediction,
    )


def build_val_set(
    z_val: torch.Tensor,
    T: int,
    repeats: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    zs, ts, noises = [], [], []
    for _ in range(repeats):
        zs.append(z_val)
        ts.append(torch.randint(0, T, (z_val.shape[0],), generator=generator))
        noises.append(torch.randn(z_val.shape, generator=generator))
    return torch.cat(zs), torch.cat(ts), torch.cat(noises)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    z_val: torch.Tensor,
    t_val: torch.Tensor,
    noise_val: torch.Tensor,
    sched: DiffusionSchedule,
    device: str,
    batch_size: int = 128,
    prediction: str = "epsilon",
) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    for i in range(0, z_val.shape[0], batch_size):
        z0 = z_val[i : i + batch_size].to(device)
        t = t_val[i : i + batch_size].to(device)
        noise = noise_val[i : i + batch_size].to(device)
        z_t = q_sample(z0, t, noise, sched)
        out = model(z_t, t)
        target = (
            noise if prediction == "epsilon" else v_target(z0, noise, t, sched)
        )
        total += F.mse_loss(out, target, reduction="sum").item()
        count += noise.numel()
    if was_training:
        model.train()
    return total / count


def train_one_epoch(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    sched: DiffusionSchedule,
    device: str,
    ema_decay: float,
    grad_clip: float,
    prediction: str = "epsilon",
) -> float:
    model.train()
    total = 0.0
    count = 0
    for (z0,) in loader:
        z0 = z0.to(device)
        noise = torch.randn_like(z0)
        t = torch.randint(0, sched.T, (z0.shape[0],), device=device)
        z_t = q_sample(z0, t, noise, sched)

        out = model(z_t, t)
        target = (
            noise if prediction == "epsilon" else v_target(z0, noise, t, sched)
        )
        loss = F.mse_loss(out, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite diffusion training loss")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        update_ema(ema_model, model, ema_decay)

        total += loss.item() * z0.numel()
        count += z0.numel()
    return total / count


def train_one_epoch_otf(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    sched: DiffusionSchedule,
    device: str,
    ema_decay: float,
    grad_clip: float,
    prediction: str,
    ae: Autoencoder,
    mean_b: torch.Tensor,
    std_b: torch.Tensor,
    aug_gen: torch.Generator,
    aug_views: int,
    aug_shift_px: float,
    aug_scale: float,
    aug_rot_deg: float,
    aug_flip_prob: float,
) -> float:
    model.train()
    total = 0.0
    count = 0
    for x in loader:
        x = x.to(device)
        for _ in range(aug_views):
            x_aug = random_affine_batch(
                x, aug_gen, aug_shift_px, aug_scale, aug_rot_deg, aug_flip_prob
            )
            with torch.no_grad():
                z0 = ae.encode(x_aug)
                z0 = ((z0 - mean_b) / std_b).float()

            noise = torch.randn_like(z0)
            t = torch.randint(0, sched.T, (z0.shape[0],), device=device)
            z_t = q_sample(z0, t, noise, sched)
            out = model(z_t, t)
            target = (
                noise
                if prediction == "epsilon"
                else v_target(z0, noise, t, sched)
            )
            loss = F.mse_loss(out, target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite diffusion training loss")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            update_ema(ema_model, model, ema_decay)
            total += loss.item() * z0.numel()
            count += z0.numel()
    return total / count


def min_sq_dists(
    query: torch.Tensor,
    ref: torch.Tensor,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = query.reshape(query.shape[0], -1).float()
    r = ref.reshape(ref.shape[0], -1).float()
    r2 = r.pow(2).sum(dim=1)
    vals, idxs = [], []
    for i in range(0, q.shape[0], batch_size):
        qb = q[i : i + batch_size]
        d = (
            qb.pow(2).sum(dim=1, keepdim=True) + r2[None, :] - 2.0 * (qb @ r.T)
        ).clamp_min(0.0)
        v, ix = d.min(dim=1)
        vals.append(v)
        idxs.append(ix)
    return torch.cat(vals), torch.cat(idxs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--latents-train", default="outputs/latents/latents_train.pt"
    )
    parser.add_argument(
        "--latents-val", default="outputs/latents/latents_val.pt"
    )
    parser.add_argument(
        "--latent-stats", default="outputs/latents/latent_stats.pt"
    )
    parser.add_argument(
        "--latents-ref", default="outputs/latents/latents_train.pt"
    )
    parser.add_argument("--ae-ckpt", default="outputs/ae16/ae_best.pt")
    parser.add_argument("--out-dir", default="outputs/diffusion_v2_vpred")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-repeats", type=int, default=4)
    parser.add_argument("--sample-every", type=int, default=25)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--snapshot-every", type=int, default=50)
    parser.add_argument("--prediction", choices=("epsilon", "v"), default="v")
    parser.add_argument("--final-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--on-the-fly-aug", action="store_true")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--aug-views", type=int, default=4)
    parser.add_argument("--aug-shift-px", type=float, default=2.0)
    parser.add_argument("--aug-scale", type=float, default=0.05)
    parser.add_argument("--aug-rot-deg", type=float, default=4.0)
    parser.add_argument("--aug-flip-prob", type=float, default=0.0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    z_val = torch.load(
        args.latents_val, map_location="cpu", weights_only=True
    ).float()
    z_ref = torch.load(
        args.latents_ref, map_location="cpu", weights_only=True
    ).float()
    assert (
        z_val.ndim == 4 and tuple(z_val.shape[1:]) == LATENT_SHAPE
    ), z_val.shape
    assert torch.isfinite(z_val).all(), "non-finite val latents"
    assert (
        z_ref.ndim == 4 and tuple(z_ref.shape[1:]) == LATENT_SHAPE
    ), z_ref.shape

    stats = torch.load(
        args.latent_stats, map_location="cpu", weights_only=True
    )
    mean = stats["mean"].float()
    std = stats["std"].float()
    mean_b = mean.to(device).view(1, -1, 1, 1)
    std_b = std.to(device).view(1, -1, 1, 1)
    ae = load_ae(args.ae_ckpt, device)

    loader_gen = torch.Generator().manual_seed(args.seed)
    if args.on_the_fly_aug:
        if args.aug_views < 1:
            raise ValueError("--aug-views must be >= 1")
        train_ds = EmojiDataset("train", args.data_dir)
        if len(train_ds) != z_ref.shape[0]:
            raise ValueError(
                f"Train image count {len(train_ds)} != reference latents "
                f"{z_ref.shape[0]}"
            )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=False,
            generator=loader_gen,
        )
        n_train = len(train_ds)
    else:
        z_train = torch.load(
            args.latents_train, map_location="cpu", weights_only=True
        ).float()
        assert (
            z_train.ndim == 4 and tuple(z_train.shape[1:]) == LATENT_SHAPE
        ), z_train.shape
        assert torch.isfinite(z_train).all(), "non-finite train latents"
        train_loader = DataLoader(
            TensorDataset(z_train),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=False,
            generator=loader_gen,
        )
        n_train = len(z_train)

    sched = DiffusionSchedule.cosine(T=1000).to(device)
    z_val_rep, t_val, noise_val = build_val_set(
        z_val, sched.T, repeats=args.val_repeats, seed=args.seed + 1
    )
    model = SmallUNet(**UNET_CONFIG).to(device)
    ema_model = SmallUNet(**UNET_CONFIG).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.min_lr
    )

    n_params = sum(p.numel() for p in model.parameters())
    run_config = {
        "unet": UNET_CONFIG,
        "latent_shape": list(LATENT_SHAPE),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "ema_decay": args.ema_decay,
        "grad_clip": args.grad_clip,
        "schedule": {"type": "cosine", "T": sched.T, "s": 0.008},
        "prediction": args.prediction,
        "seed": args.seed,
        "aug": {
            "mode": "on-the-fly" if args.on_the_fly_aug else "offline",
            "views": args.aug_views if args.on_the_fly_aug else 1,
            "shift_px": args.aug_shift_px,
            "scale": args.aug_scale,
            "rot_deg": args.aug_rot_deg,
            "flip_prob": args.aug_flip_prob,
        },
    }

    def make_checkpoint(epoch: int, metrics: dict) -> dict:
        return {
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "unet_config": UNET_CONFIG,
            "diffusion_config": run_config["schedule"],
            "latent_shape": list(LATENT_SHAPE),
            "latent_mean": mean,
            "latent_std": std,
            "epoch": epoch,
            "metrics": metrics,
            "prediction": args.prediction,
        }

    aug_gen = torch.Generator(device=device).manual_seed(args.seed + 123)
    aug_msg = "on-the-fly" if args.on_the_fly_aug else "offline"
    if args.on_the_fly_aug:
        aug_msg += (
            f" views={args.aug_views} flip={args.aug_flip_prob} "
            f"shift={args.aug_shift_px} scale={args.aug_scale} "
            f"rot={args.aug_rot_deg}"
        )

    print(
        f"device={device} | params={n_params:,} | train={n_train} "
        f"val={len(z_val)} | epochs={args.epochs} batch={args.batch_size} "
        f"lr={args.lr} ema={args.ema_decay} | aug={aug_msg}",
        flush=True,
    )

    history: list[dict] = []
    best_val = float("inf")
    best_epoch = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep0 = time.time()
        lr_now = float(opt.param_groups[0]["lr"])

        if args.on_the_fly_aug:
            train_mse = train_one_epoch_otf(
                model,
                ema_model,
                train_loader,
                opt,
                sched,
                device,
                args.ema_decay,
                args.grad_clip,
                args.prediction,
                ae,
                mean_b,
                std_b,
                aug_gen,
                args.aug_views,
                args.aug_shift_px,
                args.aug_scale,
                args.aug_rot_deg,
                args.aug_flip_prob,
            )
        else:
            train_mse = train_one_epoch(
                model,
                ema_model,
                train_loader,
                opt,
                sched,
                device,
                args.ema_decay,
                args.grad_clip,
                args.prediction,
            )
        lr_sched.step()
        val_mse = evaluate(
            ema_model,
            z_val_rep,
            t_val,
            noise_val,
            sched,
            device,
            prediction=args.prediction,
        )

        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_mse": train_mse,
            "val_mse_ema": val_mse,
            "seconds": time.time() - ep0,
        }
        history.append(row)

        is_best = val_mse < best_val
        if is_best:
            best_val = val_mse
            best_epoch = epoch
            torch.save(
                make_checkpoint(epoch, row), out_dir / "diffusion_best.pt"
            )

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(
                make_checkpoint(epoch, row), out_dir / "diffusion_last.pt"
            )

        if epoch % args.snapshot_every == 0 or epoch == args.epochs:
            snap_dir = out_dir / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap = make_checkpoint(epoch, row)
            snap.pop("model")
            torch.save(snap, snap_dir / f"ema_epoch_{epoch:04d}.pt")

        (out_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "config": run_config,
                    "best_epoch": best_epoch,
                    "best_val_mse_ema": best_val,
                    "best": history[best_epoch - 1] if best_epoch else None,
                    "last": row,
                    "history": history,
                },
                indent=2,
            )
        )

        need_interval = (
            epoch == 1
            or epoch % args.sample_every == 0
            or epoch == args.epochs
        )
        if need_interval or is_best:
            z_gen = sample_fixed(
                ema_model,
                sched,
                device,
                16,
                args.sample_steps,
                args.seed + 7,
                prediction=args.prediction,
            )
            if need_interval:
                save_latent_grid(
                    z_gen,
                    ae,
                    mean,
                    std,
                    samples_dir / f"epoch_{epoch:04d}.png",
                    device,
                )
                d2, idx = min_sq_dists(z_gen.cpu(), z_ref)
                print(
                    f"  sample std={z_gen.std().item():.3f} "
                    f"nn_mse_mean={float((d2 / LATENT_DIM).mean()):.3f} "
                    f"unique={int(idx.unique().numel())}/{len(idx)}",
                    flush=True,
                )
            if is_best:
                save_latent_grid(
                    z_gen,
                    ae,
                    mean,
                    std,
                    out_dir / "samples_best.png",
                    device,
                )
            if epoch == args.epochs:
                save_latent_grid(
                    z_gen,
                    ae,
                    mean,
                    std,
                    out_dir / "samples_last.png",
                    device,
                )

        print(
            f"epoch {epoch:3d}/{args.epochs} | lr {lr_now:.2e} | "
            f"train MSE {train_mse:.4f} | val EMA MSE {val_mse:.4f} | "
            f"{row['seconds']:.1f}s{' *best*' if is_best else ''}",
            flush=True,
        )

    # Final evaluation with best EMA checkpoint
    last_ckpt = torch.load(
        out_dir / "diffusion_last.pt", map_location=device, weights_only=True
    )
    last_model = SmallUNet(**last_ckpt["unet_config"]).to(device)
    last_model.load_state_dict(last_ckpt["ema"])
    last_model.eval()

    n_final = max(1, args.final_samples)
    cols = max(1, int(round(n_final**0.5)))
    z_final = sample_fixed(
        last_model,
        sched,
        device,
        n_final,
        args.sample_steps,
        args.seed + 100,
        prediction=args.prediction,
    )
    save_latent_grid(
        z_final,
        ae,
        mean,
        std,
        out_dir / "final_samples.png",
        device,
        cols=cols,
        n=n_final,
    )

    sample_d2, sample_idx = min_sq_dists(z_final.cpu(), z_ref)
    val_d2, _ = min_sq_dists(z_val, z_ref)
    nn_stats = {
        "num_samples": int(n_final),
        "sample_nn_mse_mean": float((sample_d2 / LATENT_DIM).mean()),
        "sample_nn_mse_median": float((sample_d2 / LATENT_DIM).median()),
        "sample_nn_mse_min": float((sample_d2 / LATENT_DIM).min()),
        "val_nn_mse_mean": float((val_d2 / LATENT_DIM).mean()),
        "val_nn_mse_median": float((val_d2 / LATENT_DIM).median()),
        "final_sample_std": float(z_final.std().item()),
        "unique_nearest_train": int(sample_idx.unique().numel()),
    }
    save_latent_grid(
        z_ref[sample_idx],
        ae,
        mean,
        std,
        out_dir / "final_nearest_train.png",
        device,
        cols=cols,
        n=n_final,
    )

    summary = {
        "n_params": n_params,
        "device": device,
        "epochs": args.epochs,
        "prediction": args.prediction,
        "min_val_epoch": best_epoch,
        "min_val_mse": best_val,
        "last_train_mse": history[-1]["train_mse"],
        "last_val_mse_ema": history[-1]["val_mse_ema"],
        "seconds": round(time.time() - t0, 1),
        "sample_steps": args.sample_steps,
        "final_samples": str(out_dir / "final_samples.png"),
        "final_nearest_train": str(out_dir / "final_nearest_train.png"),
        "min_val_checkpoint": str(out_dir / "diffusion_best.pt"),
        "last_checkpoint": str(out_dir / "diffusion_last.pt"),
        "snapshot_dir": str(out_dir / "snapshots"),
        "nn_stats": nn_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
