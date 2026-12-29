import argparse
from pathlib import Path

import torch

from emyoji.augment import random_affine_batch
from emyoji.data import EmojiDataset
from emyoji.train_diffusion import load_ae


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ae-ckpt", default="outputs/ae16/ae_best.pt")
    parser.add_argument(
        "--latents-train", default="outputs/latents/latents_train.pt"
    )
    parser.add_argument(
        "--latent-stats", default="outputs/latents/latent_stats.pt"
    )
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument(
        "--out", default="outputs/latents/latents_train_aug.pt"
    )
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--max-shift-px", type=float, default=2.0)
    parser.add_argument("--max-scale", type=float, default=0.05)
    parser.add_argument("--max-rot-deg", type=float, default=4.0)
    parser.add_argument("--flip-prob", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ae = load_ae(args.ae_ckpt, device)

    stats = torch.load(
        args.latent_stats, map_location="cpu", weights_only=True
    )
    mean = stats["mean"].float().view(1, -1, 1, 1)
    std = stats["std"].float().view(1, -1, 1, 1)

    z_orig = torch.load(
        args.latents_train, map_location="cpu", weights_only=True
    ).float()
    ds = EmojiDataset("train", args.data_dir)
    assert len(ds) == z_orig.shape[0], (len(ds), z_orig.shape)

    generator = torch.Generator().manual_seed(args.seed)
    chunks = [z_orig]

    for copy_idx in range(args.copies):
        out_chunks = []
        for start in range(0, len(ds), args.batch_size):
            end = min(start + args.batch_size, len(ds))
            x = torch.stack([ds[j] for j in range(start, end)]).to(device)
            x_aug = random_affine_batch(
                x,
                generator,
                args.max_shift_px,
                args.max_scale,
                args.max_rot_deg,
                args.flip_prob,
            )
            z = ae.encode(x_aug).cpu()
            z = (z - mean) / std
            out_chunks.append(z.float())

        z_aug = torch.cat(out_chunks, dim=0)
        chunks.append(z_aug)
        print(
            f"copy {copy_idx + 1}/{args.copies}: "
            f"shape={tuple(z_aug.shape)} std={z_aug.std().item():.3f}",
            flush=True,
        )

    z_all = torch.cat(chunks, dim=0)
    assert torch.isfinite(z_all).all(), "non-finite augmented latents"
    torch.save(z_all, out_path)

    print(f"saved {out_path} shape={tuple(z_all.shape)}")
    print(
        "per-channel std:",
        [round(float(v), 3) for v in z_all.std(dim=(0, 2, 3))],
    )


if __name__ == "__main__":
    main()
