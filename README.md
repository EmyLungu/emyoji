<p align="center">
  <strong>Version 0.1.4 · Small Two-stage Latent Diffusion built from scratch in PyTorch</strong>
  <br/>
  <img src="preview/sample.gif" alt="Denoising animation"/>
</p>

Emyoji trains an emoji generator in two stages: a frozen autoencoder compresses
64×64 RGB emojis into 16×16×4 latents, and a compact UNet learns v-prediction
diffusion over that latent space. Samples are generated with DDIM and decoded
back to pixels through the frozen Stage 1 decoder.

Built without `diffusers` or `torchvision`, only PyTorch, NumPy, and PIL.

---

## Architecture & training

| Component | Implementation |
|---|---|
| Dataset | 2,486 exact-deduplicated emoji images, 64×64 RGB on white; seed-42 split: 2,237 train / 249 val (10%) |
| Stage 1 - AE | Convolutional autoencoder, `base=32`, `downsample=2`, latent shape `16×16×4`; frozen after validation gate: PSNR 27.79 dB, SSIM 0.9197 |
| Stage 2 - UNet | 12.8M-parameter UNet, `base=96`, `time_dim=512`, `blocks_per_level=2`, `dropout=0.05` |
| Conditioning | FiLM time conditioning in every ResBlock |
| Attention | Self-attention at 16×16, 8×8 and 4×4 resolutions |
| Diffusion | Cosine schedule, `T=1000`, v-prediction |
| Data | On-the-fly affine augmentation through the frozen AE: 4 views per batch, ±2 px shift, ±5% scale, ≤4° rotation, 0% horizontal flips |
| Optimisation | 400 epochs, batch 128, AdamW, lr `2e-4 → 1e-5` cosine, weight decay `0.03`, EMA `0.999`, gradient clipping `1.0` |
| Sampling | DDIM, 50 steps; interactive demo supports 25/50/100 steps |
| Training run | ~1 h 40 min on a single GPU; ~28.8k optimizer steps |

---

## Results & Interactive demo

![Showcase samples](preview/showcase.png)

![Web demo](preview/website.png)