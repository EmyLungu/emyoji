import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from emyoji.data import EmojiDataset
from emyoji.models.ae import Autoencoder


def load_ae(path: Path, device: str) -> tuple[Autoencoder, dict]:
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
    return model, ckpt


@torch.no_grad()
def encode_split(
    model: Autoencoder,
    dataset: EmojiDataset,
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, DataLoader]:
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    latents = []
    for x in loader:
        z = model.encode(x.to(device))
        latents.append(z.cpu())
    return torch.cat(latents, dim=0).float(), loader


@torch.no_grad()
def val_psnr_from_normalized(
    model: Autoencoder,
    loader: DataLoader,
    z_norm: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
) -> float:
    total = 0.0
    n = 0
    offset = 0
    mean_b = mean.to(device).view(1, -1, 1, 1)
    std_b = std.to(device).view(1, -1, 1, 1)

    for x in loader:
        x = x.to(device)
        bs = x.shape[0]
        z = z_norm[offset : offset + bs].to(device) * std_b + mean_b
        x_hat = model.decode(z).clamp(-1, 1)
        mse01 = ((x_hat - x) / 2.0).pow(2).flatten(1).mean(1).clamp_min(1e-12)
        psnr = 10.0 * torch.log10(1.0 / mse01)
        total += float(psnr.sum().item())
        n += bs
        offset += bs

    assert offset == z_norm.shape[0]
    return total / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--out-dir", default="outputs/latents")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_ae(args.ckpt, device)
    cfg = ckpt["config"]
    latent_size = cfg["image_size"] // (2 ** cfg["downsample"])
    expected_shape = (cfg["latent_channels"], latent_size, latent_size)

    train_ds = EmojiDataset("train", args.data_dir)
    val_ds = EmojiDataset("val", args.data_dir)

    z_train_raw, _ = encode_split(model, train_ds, args.batch_size, device)
    z_val_raw, val_loader = encode_split(
        model, val_ds, args.batch_size, device
    )

    assert z_train_raw.shape[1:] == expected_shape, z_train_raw.shape
    assert z_val_raw.shape[1:] == expected_shape, z_val_raw.shape
    assert torch.isfinite(z_train_raw).all(), "non-finite train latents"
    assert torch.isfinite(z_val_raw).all(), "non-finite val latents"

    # Per-channel statistics over the training latents only: [C]
    z64 = z_train_raw.double()
    mean = z64.mean(dim=(0, 2, 3))
    std = z64.std(dim=(0, 2, 3), unbiased=False).clamp_min(1e-6)

    mean_f = mean.float()
    std_f = std.float()
    mean_b = mean_f.view(1, -1, 1, 1)
    std_b = std_f.view(1, -1, 1, 1)

    z_train = (z_train_raw - mean_b) / std_b
    z_val = (z_val_raw - mean_b) / std_b

    norm_mean = z_train.double().mean(dim=(0, 2, 3))
    norm_std = z_train.double().std(dim=(0, 2, 3), unbiased=False)
    assert torch.allclose(
        norm_mean, torch.zeros_like(norm_mean), atol=1e-4
    ), norm_mean
    assert torch.allclose(
        norm_std, torch.ones_like(norm_std), atol=1e-4
    ), norm_std

    roundtrip_psnr = val_psnr_from_normalized(
        model, val_loader, z_val, mean_f, std_f, device
    )
    ckpt_psnr = float(ckpt["metrics"]["val_psnr"])
    delta = abs(roundtrip_psnr - ckpt_psnr)
    if delta > 0.05:
        raise RuntimeError(
            f"Round-trip PSNR mismatch: {roundtrip_psnr:.3f} vs ckpt {ckpt_psnr:.3f}"
        )

    torch.save(z_train, out_dir / "latents_train.pt")
    torch.save(z_val, out_dir / "latents_val.pt")
    torch.save(
        {
            "mean": mean_f,
            "std": std_f,
            "num_train": int(z_train.shape[0]),
            "latent_shape": list(z_train.shape[1:]),
            "ae_val_psnr": ckpt_psnr,
            "roundtrip_val_psnr": float(roundtrip_psnr),
        },
        out_dir / "latent_stats.pt",
    )

    summary = {
        "train_latents": list(z_train.shape),
        "val_latents": list(z_val.shape),
        "latent_mean": [round(v, 5) for v in mean_f.tolist()],
        "latent_std": [round(v, 5) for v in std_f.tolist()],
        "normalized_train_mean": [round(v, 5) for v in norm_mean.tolist()],
        "normalized_train_std": [round(v, 5) for v in norm_std.tolist()],
        "ae_val_psnr": round(ckpt_psnr, 3),
        "roundtrip_val_psnr": round(float(roundtrip_psnr), 3),
        "roundtrip_psnr_delta": round(delta, 4),
    }
    (out_dir / "latent_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
