import argparse
from pathlib import Path

import torch

from emyoji.diffusion.sampling import ddim_sample
from emyoji.diffusion.schedule import DiffusionSchedule
from emyoji.models.unet import SmallUNet
from emyoji.train_diffusion import (
    LATENT_SHAPE,
    load_ae,
    min_sq_dists,
    save_latent_grid,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ae-ckpt", default="outputs/ae16/ae_best.pt")
    parser.add_argument(
        "--latents-train", default="outputs/latents/latents_train.pt"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=142)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)

    model = SmallUNet(**ckpt["unet_config"]).to(device)
    state = ckpt["ema"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state)
    model.eval()

    sched = DiffusionSchedule.cosine(T=1000).to(device)
    prediction = ckpt.get("prediction", "epsilon")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    z = ddim_sample(
        model,
        sched,
        (args.samples, *LATENT_SHAPE),
        steps=args.steps,
        device=device,
        generator=generator,
        prediction=prediction,
    )

    mean = ckpt["latent_mean"].float()
    std = ckpt["latent_std"].float()
    ae = load_ae(args.ae_ckpt, device)
    cols = max(1, int(round(args.samples**0.5)))
    save_latent_grid(
        z,
        ae,
        mean,
        std,
        Path(args.out),
        device,
        cols=cols,
        n=args.samples,
    )

    z_train = torch.load(
        args.latents_train, map_location="cpu", weights_only=True
    ).float()
    d2, idx = min_sq_dists(z.cpu(), z_train)
    lat_dim = int(z[0].numel())

    ch_std = [round(float(v), 3) for v in z.std(dim=(0, 2, 3), unbiased=False)]
    print(
        f"prediction={prediction} epoch={ckpt.get('epoch')} "
        f"std={z.std().item():.4f} ch_std={ch_std}"
    )
    print(
        f"sample_nn_mse_mean={float((d2 / lat_dim).mean()):.4f} "
        f"median={float((d2 / lat_dim).median()):.4f} "
        f"unique_nearest={int(idx.unique().numel())}/{len(idx)}"
    )


if __name__ == "__main__":
    main()
