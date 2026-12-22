from __future__ import annotations
from pathlib import Path
import json
import random
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from emyoji.models.ae import Autoencoder

SEED = 42
STEPS = 3000
BATCH = 16
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def psnr_01(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    x01 = (x + 1.0) / 2.0
    r01 = (x_hat + 1.0) / 2.0
    mse = F.mse_loss(r01, x01).clamp_min(1e-12)
    return 10.0 * torch.log10(1.0 / mse)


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


def main() -> None:
    set_seed(SEED)

    images = torch.load("data/processed/images_64.pt", weights_only=True)
    split = json.loads(Path("data/processed/split.json").read_text())

    rng = np.random.default_rng(SEED)
    pick = rng.choice(split["train"], size=BATCH, replace=False)
    idx = torch.tensor(pick, dtype=torch.long)
    x = (images[idx].float() / 127.5 - 1.0).to(DEVICE)

    model = Autoencoder(in_channels=3, base=32, latent_channels=4).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=STEPS, eta_min=1e-5
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={DEVICE} | params={n_params:,} | input={tuple(x.shape)}")

    model.train()
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)

        x_hat, z = model(x)
        if step == 1:
            assert z.shape == (BATCH, 4, 8, 8), z.shape
            assert x_hat.shape == x.shape, x_hat.shape

        loss = F.mse_loss(x_hat, x)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr_now = sched.get_last_lr()[0]
        sched.step()

        if step == 1 or step % 250 == 0 or step == STEPS:
            with torch.no_grad():
                p = psnr_01(x, x_hat)
                l1 = F.l1_loss(x_hat, x)
            print(
                f"step {step:4d} | MSE {loss.item():.6f} | L1 {l1.item():.4f} | "
                f"PSNR {p.item():.2f} dB | lr {lr_now:.2e} | z {tuple(z.shape)}"
            )

    model.eval()
    with torch.no_grad():
        x_hat, z = model(x)
        final_l1 = F.l1_loss(x_hat, x).item()
        final_mse = F.mse_loss(x_hat, x).item()
        final_psnr = psnr_01(x, x_hat).item()
        per_image = [
            psnr_01(x[i : i + 1], x_hat[i : i + 1]).item()
            for i in range(BATCH)
        ]

    save_pair_grid(x, x_hat, Path("outputs/ae/overfit_recon.png"))
    print(
        json.dumps(
            {
                "final_l1": round(final_l1, 4),
                "final_mse_neg1_1": round(final_mse, 6),
                "final_psnr_db": round(final_psnr, 2),
                "min_image_psnr_db": round(min(per_image), 2),
                "latent_shape": list(z.shape),
                "grid": "outputs/ae/overfit_recon.png",
            },
            indent=2,
        )
    )
    print(
        "OVERFIT GATE:",
        "PASS" if final_psnr > 35.0 and final_l1 < 0.025 else "FAIL",
    )


if __name__ == "__main__":
    main()
