import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from emyoji.diffusion.sampling import ddim_sample
from emyoji.diffusion.schedule import DiffusionSchedule
from emyoji.models.unet import SmallUNet
from emyoji.train_diffusion import (
    LATENT_SHAPE,
    load_ae,
    min_sq_dists,
    save_latent_grid,
)


def load_model(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SmallUNet(**ckpt["unet_config"]).to(device)
    state = ckpt["ema"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state)
    model.eval()
    return ckpt, model


@torch.no_grad()
def sample_all(model, sched, device, n, steps, seed, prediction, batch_size):
    gen = torch.Generator(device=device).manual_seed(seed)
    chunks = []
    for start in range(0, n, batch_size):
        b = min(batch_size, n - start)
        z = ddim_sample(
            model,
            sched,
            (b, *LATENT_SHAPE),
            steps=steps,
            device=device,
            generator=gen,
            prediction=prediction,
        )
        chunks.append(z.cpu())
    return torch.cat(chunks)


@torch.no_grad()
def decode_all(z, ae, mean, std, device, batch_size=64):
    mean_b = mean.to(device).view(1, -1, 1, 1)
    std_b = std.to(device).view(1, -1, 1, 1)
    out = []
    for i in range(0, z.shape[0], batch_size):
        zb = z[i : i + batch_size].to(device)
        x = ae.decode(zb * std_b + mean_b).clamp(-1, 1)
        out.append(((x.cpu() + 1.0) * 127.5).round().byte())
    return torch.cat(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ae-ckpt", default="outputs/ae16/ae_best.pt")
    p.add_argument(
        "--latents-train", default="outputs/latents/latents_train.pt"
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=142)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--select", default="")
    p.add_argument("--cols", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt, model = load_model(args.ckpt, device)
    mean = ckpt["latent_mean"].float()
    std = ckpt["latent_std"].float()
    ae = load_ae(args.ae_ckpt, device)

    if args.select:
        indices = [int(x) for x in args.select.split(",") if x.strip()]
        z_all = torch.load(
            out_dir / "latents.pt", map_location="cpu", weights_only=True
        )
        z_sel = z_all[indices]
        cols = args.cols or max(1, int(round(len(indices) ** 0.5)))
        save_latent_grid(
            z_sel,
            ae,
            mean,
            std,
            out_dir / "showcase.png",
            device,
            cols=cols,
            n=len(indices),
        )
        print(
            f"wrote {out_dir / 'showcase.png'} ({len(indices)} samples, cols={cols})"
        )
        return

    T = int(ckpt.get("diffusion_config", {}).get("T", 1000))
    sched = DiffusionSchedule.cosine(T=T).to(device)
    z = sample_all(
        model,
        sched,
        device,
        args.samples,
        args.steps,
        args.seed,
        ckpt.get("prediction", "v"),
        args.batch_size,
    )
    torch.save(z, out_dir / "latents.pt")

    z_train = torch.load(
        args.latents_train, map_location="cpu", weights_only=True
    ).float()
    d2, nearest = min_sq_dists(z, z_train)
    scores = d2 / z[0].numel()
    per_sample = scores.tolist()
    near = nearest.tolist()
    stats = {
        "epoch": ckpt.get("epoch"),
        "seed": args.seed,
        "samples": args.samples,
        "steps": args.steps,
        "nn_mse_mean": float(scores.mean()),
        "nn_mse_median": float(scores.median()),
        "nn_mse_min": float(scores.min()),
        "unique_nearest": len(set(near)),
        "per_sample": [
            {"index": i, "nn_mse": per_sample[i], "nearest_train": near[i]}
            for i in range(len(per_sample))
        ],
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"nn_mse mean={stats['nn_mse_mean']:.4f} "
        f"median={stats['nn_mse_median']:.4f} "
        f"min={stats['nn_mse_min']:.4f} "
        f"unique={stats['unique_nearest']}/{args.samples}"
    )

    pixels = decode_all(z, ae, mean, std, device, args.batch_size)
    tiles_dir = out_dir / "tiles"
    sheets_dir = out_dir / "sheets"
    tiles_dir.mkdir(exist_ok=True)
    sheets_dir.mkdir(exist_ok=True)

    tile_size, sheet_side = 128, 8
    per_sheet = sheet_side * sheet_side
    tiles = []
    for i in range(pixels.shape[0]):
        im = Image.fromarray(pixels[i].permute(1, 2, 0).numpy()).resize(
            (tile_size, tile_size), Image.Resampling.LANCZOS
        )
        im.save(tiles_dir / f"{i:04d}.png")
        tiles.append(im)

    for s0 in range(0, len(tiles), per_sheet):
        chunk = tiles[s0 : s0 + per_sheet]
        rows = (len(chunk) + sheet_side - 1) // sheet_side
        sheet = Image.new(
            "RGB", (sheet_side * tile_size, rows * tile_size), "white"
        )
        draw = ImageDraw.Draw(sheet)
        for j, im in enumerate(chunk):
            x = (j % sheet_side) * tile_size
            y = (j // sheet_side) * tile_size
            sheet.paste(im, (x, y))
            idx = s0 + j
            draw.text(
                (x + 4, y + 4),
                str(idx),
                fill="black",
                stroke_width=1,
                stroke_fill="white",
            )
        sheet.save(sheets_dir / f"sheet_{s0 // per_sheet:02d}.png")
    print(f"wrote {len(tiles)} tiles and {sheets_dir} sheets")


if __name__ == "__main__":
    main()
