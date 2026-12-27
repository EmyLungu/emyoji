import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity
from torch.nn import functional as F
from torch.utils.data import DataLoader

from emyoji.data import EmojiDataset
from emyoji.models.ae import Autoencoder

SEED = 42
IN_CHANNELS = 3
BASE = 32
LATENT_CHANNELS = 4
IMAGE_SIZE = 64
DOWNSAMPLE = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_pair_grid(x, x_hat, path: Path, n: int = 8, scale: int = 2) -> None:
    x = ((x.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    r = ((x_hat.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    tile = 64 * scale
    n = min(n, x.shape[0])
    sheet = Image.new("RGB", (n * tile, 2 * tile), "white")
    for i in range(n):
        inp = Image.fromarray(x[i].permute(1, 2, 0).numpy()).resize(
            (tile, tile), Image.Resampling.LANCZOS
        )
        rec = Image.fromarray(r[i].permute(1, 2, 0).numpy()).resize(
            (tile, tile), Image.Resampling.LANCZOS
        )
        sheet.paste(inp, (i * tile, 0))
        sheet.paste(rec, (i * tile, tile))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def mean_ssim(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    xn = ((x.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    rn = ((x_hat.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    xn = xn.permute(0, 2, 3, 1).numpy()
    rn = rn.permute(0, 2, 3, 1).numpy()
    vals = [
        structural_similarity(a, b, data_range=255, channel_axis=-1)
        for a, b in zip(xn, rn)
    ]
    return float(np.mean(vals))


def train_one_epoch(
    model: Autoencoder,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: str,
) -> dict:
    model.train()
    mse_sum = 0.0
    l1_sum = 0.0
    elems = 0

    for x in loader:
        x = x.to(device)
        opt.zero_grad(set_to_none=True)
        x_hat, _ = model(x)
        loss = F.mse_loss(x_hat, x)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            mse_sum += loss.item() * x.numel()
            l1_sum += F.l1_loss(x_hat, x).item() * x.numel()
            elems += x.numel()

    return {"mse": mse_sum / elems, "l1": l1_sum / elems}


@torch.no_grad()
def evaluate(
    model: Autoencoder,
    loader: DataLoader,
    device: str,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    model.eval()
    mse_sum = 0.0
    l1_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    n_images = 0
    z_sum = torch.zeros(LATENT_CHANNELS, dtype=torch.float64)
    z_sq = torch.zeros(LATENT_CHANNELS, dtype=torch.float64)
    z_count = 0
    vis_x: list[torch.Tensor] = []
    vis_r: list[torch.Tensor] = []
    n_vis = 0

    for x in loader:
        x = x.to(device)
        x_hat, z = model(x)
        bs = x.shape[0]

        mse_sum += F.mse_loss(x_hat, x, reduction="sum").item()
        l1_sum += F.l1_loss(x_hat, x, reduction="sum").item()

        per_img_mse_01 = (
            (((x_hat.clamp(-1, 1) - x) / 2.0) ** 2)
            .flatten(1)
            .mean(1)
            .clamp_min(1e-12)
        )
        psnr = 10.0 * torch.log10(1.0 / per_img_mse_01)
        psnr_sum += float(psnr.sum().item())
        ssim_sum += mean_ssim(x, x_hat) * bs
        n_images += bs

        zc = z.detach().cpu().double()
        z_sum += zc.sum(dim=(0, 2, 3))
        z_sq += (zc * zc).sum(dim=(0, 2, 3))
        z_count += zc.shape[0] * zc.shape[2] * zc.shape[3]

        if n_vis < 8:
            take = min(8 - n_vis, bs)
            vis_x.append(x[:take].detach().cpu())
            vis_r.append(x_hat[:take].detach().cpu())
            n_vis += take

    numel = n_images * IN_CHANNELS * IMAGE_SIZE * IMAGE_SIZE
    z_mean = z_sum / z_count
    z_var = (z_sq / z_count - z_mean * z_mean).clamp_min(0.0)
    z_std = [float(v) for v in z_var.sqrt().tolist()]

    metrics = {
        "mse": float(mse_sum / numel),
        "l1": float(l1_sum / numel),
        "psnr": float(psnr_sum / n_images),
        "ssim": float(ssim_sum / n_images),
        "z_std_per_channel": z_std,
        "z_std_min": float(min(z_std)),
    }
    return metrics, torch.cat(vis_x), torch.cat(vis_r)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--out-dir", type=str, default="outputs/ae")
    args = parser.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = EmojiDataset("train", args.data_dir)
    val_ds = EmojiDataset("val", args.data_dir)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = Autoencoder(
        in_channels=IN_CHANNELS,
        base=BASE,
        latent_channels=LATENT_CHANNELS,
        downsample=DOWNSAMPLE,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-5
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} | params={n_params:,} | "
        f"train={len(train_ds)} val={len(val_ds)} | "
        f"epochs={args.epochs} batch={args.batch_size} lr={args.lr}",
        flush=True,
    )

    config = {
        "in_channels": IN_CHANNELS,
        "base": BASE,
        "latent_channels": LATENT_CHANNELS,
        "downsample": DOWNSAMPLE,
        "image_size": IMAGE_SIZE,
    }

    def checkpoint(epoch: int, metrics: dict) -> dict:
        return {
            "model": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "metrics": metrics,
        }

    history: list[dict] = []
    best_psnr = -float("inf")
    best_metrics: dict | None = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_now = float(opt.param_groups[0]["lr"])
        tr = train_one_epoch(model, train_loader, opt, device)
        sched.step()
        val, vis_x, vis_r = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        tr_psnr = 10.0 * math.log10(4.0 / max(tr["mse"], 1e-12))

        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_mse": tr["mse"],
            "train_l1": tr["l1"],
            "train_psnr": tr_psnr,
            "val_mse": val["mse"],
            "val_l1": val["l1"],
            "val_psnr": val["psnr"],
            "val_ssim": val["ssim"],
            "z_std_per_channel": val["z_std_per_channel"],
            "z_std_min": val["z_std_min"],
            "seconds": elapsed,
        }
        history.append(row)

        is_best = val["psnr"] > best_psnr
        if is_best:
            best_psnr = val["psnr"]
            best_epoch = epoch
            best_metrics = dict(row)
            torch.save(checkpoint(epoch, best_metrics), out_dir / "ae_best.pt")
            save_pair_grid(vis_x, vis_r, out_dir / "recon_val.png")

        torch.save(checkpoint(epoch, row), out_dir / "ae_last.pt")
        (out_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "config": config,
                    "best_epoch": best_epoch,
                    "best": best_metrics,
                    "last": row,
                    "history": history,
                },
                indent=2,
            )
        )

        print(
            f"epoch {epoch:3d}/{args.epochs} | lr {lr_now:.2e} | "
            f"train MSE {tr['mse']:.5f} PSNR {tr_psnr:5.2f} | "
            f"val MSE {val['mse']:.5f} L1 {val['l1']:.4f} "
            f"PSNR {val['psnr']:5.2f} SSIM {val['ssim']:.4f} | "
            f"z_std_min {val['z_std_min']:.3f} | {elapsed:5.1f}s"
            f"{' *best*' if is_best else ''}",
            flush=True,
        )

    assert best_metrics is not None, "No validation metrics recorded"
    model.eval()
    with torch.no_grad():
        x_tr = train_ds.images[:8].float() / 127.5 - 1.0
        r_tr, _ = model(x_tr.to(device))
    save_pair_grid(x_tr, r_tr.cpu(), out_dir / "recon_train.png")
    save_pair_grid(vis_x, vis_r, out_dir / "recon_val_last.png")

    latent_ok = best_metrics["z_std_min"] > 0.05
    gate_ok = (
        best_metrics["val_psnr"] >= 26.0
        and best_metrics["val_ssim"] >= 0.85
        and latent_ok
    )
    target_ok = (
        best_metrics["val_psnr"] >= 29.0 and best_metrics["val_ssim"] >= 0.90
    )

    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_val_psnr": round(best_metrics["val_psnr"], 2),
                "best_val_ssim": round(best_metrics["val_ssim"], 4),
                "z_std_per_channel": [
                    round(v, 3) for v in best_metrics["z_std_per_channel"]
                ],
                "latent_ok": latent_ok,
                "checkpoint": str(out_dir / "ae_best.pt"),
            },
            indent=2,
        )
    )
    print(
        "VAL GATE:",
        "PASS" if gate_ok else "FAIL",
        "| TARGET:",
        "PASS" if target_ok else "NOT YET",
    )


if __name__ == "__main__":
    main()
