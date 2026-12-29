import argparse
import base64
import io
import json
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emyoji.diffusion.schedule import DiffusionSchedule
from emyoji.models.unet import SmallUNet
from emyoji.train_diffusion import LATENT_SHAPE, load_ae, min_sq_dists

WEB_DIR = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}


class App:
    pass


def load_app(args) -> App:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = SmallUNet(**ckpt["unet_config"]).to(device)
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])
    model.eval()

    app = App()
    app.device = device
    app.model = model
    app.ae = load_ae(args.ae_ckpt, device)
    T = int(ckpt.get("diffusion_config", {}).get("T", 1000))
    app.sched = DiffusionSchedule.cosine(T=T).to(device)
    app.prediction = ckpt.get("prediction", "v")

    mean = ckpt["latent_mean"].float()
    std = ckpt["latent_std"].float()
    app.mean_b = mean.to(device).view(1, -1, 1, 1)
    app.std_b = std.to(device).view(1, -1, 1, 1)
    app.latents_train = torch.load(
        args.latents_train, map_location="cpu", weights_only=True
    ).float()
    app.lock = threading.Lock()
    app.info = {
        "checkpoint": str(Path(args.checkpoint)),
        "epoch": ckpt.get("epoch"),
        "params": sum(p.numel() for p in model.parameters()),
        "device": device,
        "latent_shape": list(LATENT_SHAPE),
    }
    return app


def encode_latent(z: torch.Tensor) -> str:
    arr = np.ascontiguousarray(z.detach().cpu().float().numpy(), dtype="<f4")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_latent(b64: str) -> torch.Tensor:
    raw = base64.b64decode(b64, validate=True)
    expected = int(np.prod(LATENT_SHAPE)) * 4
    if len(raw) != expected:
        raise ValueError(f"Invalid latent payload size: {len(raw)}")
    arr = np.frombuffer(raw, dtype="<f4").copy().reshape(1, *LATENT_SHAPE)
    return torch.from_numpy(arr)


@torch.inference_mode()
def latent_to_data_url(app: App, z: torch.Tensor, size: int = 256) -> str:
    zb = z.to(app.device).float()
    x = app.ae.decode(zb * app.std_b + app.mean_b).clamp(-1, 1)[0].cpu()
    arr = ((x + 1.0) * 127.5).round().byte().permute(1, 2, 0).numpy()
    im = Image.fromarray(arr).resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(
        "ascii"
    )


@torch.inference_mode()
def ddim_from_noise(app: App, z_init: torch.Tensor, steps: int):
    device = app.device
    sched = app.sched
    z = z_init.to(device).float()

    valid = torch.nonzero(
        sched.alphas_cumprod >= 1e-3, as_tuple=False
    ).flatten()
    t_start = int(valid[-1].item())
    timesteps = torch.linspace(t_start, 0, steps, device=device).round().long()

    capture = {
        min(steps - 1, max(0, int(round(steps * k / 6)) - 1))
        for k in range(1, 7)
    }
    frames = []

    for i, t in enumerate(timesteps):
        t_int = int(t.item())
        t_prev = int(timesteps[i + 1].item()) if i + 1 < len(timesteps) else -1
        t_batch = torch.full(
            (z.shape[0],), t_int, device=device, dtype=torch.long
        )
        out = app.model(z, t_batch)

        sqrt_ac_t = sched.sqrt_alphas_cumprod[t_int]
        sqrt_1m_t = sched.sqrt_one_minus_alphas_cumprod[t_int]
        if app.prediction == "epsilon":
            eps = out
            x0 = (z - sqrt_1m_t * eps) / sqrt_ac_t
        else:
            x0 = sqrt_ac_t * z - sqrt_1m_t * out
            eps = sqrt_1m_t * z + sqrt_ac_t * out

        alpha_prev = (
            sched.alphas_cumprod[t_prev]
            if t_prev >= 0
            else torch.tensor(1.0, device=device, dtype=torch.float32)
        )
        x0 = x0.clamp(-10.0, 10.0)
        z = alpha_prev.sqrt() * x0 + (1.0 - alpha_prev).sqrt() * eps

        if i in capture:
            frames.append((i + 1, z.detach().cpu().clone()))

    return z, frames


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[web] {self.address_string()} {fmt % args}", flush=True)

    def _json(self, status: int, obj: dict) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/info":
            self._json(200, self.server.app.info)
            return

        item = STATIC.get(path)
        if item is None:
            self._json(404, {"error": "not found"})
            return
        name, mime = item
        data = (WEB_DIR / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
            app = self.server.app
            if path == "/api/noise":
                self._noise(app, payload)
            elif path == "/api/generate":
                self._generate(app, payload)
            else:
                self._json(404, {"error": "not found"})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _noise(self, app: App, payload: dict) -> None:
        raw_seed = payload.get("seed")
        if raw_seed in (None, ""):
            seed = random.randint(0, 2**31 - 1)
        else:
            seed = int(raw_seed)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(1, *LATENT_SHAPE, generator=gen)
        with app.lock, torch.inference_mode():
            preview = latent_to_data_url(app, z)

        self._json(
            200,
            {
                "seed": seed,
                "latent_b64": encode_latent(z),
                "preview_png": preview,
            },
        )

    def _generate(self, app: App, payload: dict) -> None:
        latent_b64 = payload.get("latent_b64")
        if not isinstance(latent_b64, str) or not latent_b64:
            raise ValueError("Missing latent_b64")
        steps = max(2, min(int(payload.get("steps", 50)), 200))
        z0 = decode_latent(latent_b64)

        t0 = time.time()
        with app.lock, torch.inference_mode():
            z_final, frame_latents = ddim_from_noise(app, z0, steps)
            frames = [
                {"step": step_idx, "png": latent_to_data_url(app, zf)}
                for step_idx, zf in frame_latents
            ]
            final_png = latent_to_data_url(app, z_final)
            d2, _ = min_sq_dists(z_final.cpu(), app.latents_train)
            nn_mse = float(d2.min().item() / z_final[0].numel())
            latent_std = float(z_final.std().item())

        self._json(
            200,
            {
                "steps": steps,
                "seconds": round(time.time() - t0, 2),
                "frames": frames,
                "final_png": final_png,
                "nn_mse": nn_mse,
                "latent_std": latent_std,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=str(
            ROOT / "outputs/diffusion_v4_otf_attn16/diffusion_last.pt"
        ),
    )
    parser.add_argument(
        "--ae-ckpt",
        default=str(ROOT / "outputs/ae16/ae_best.pt"),
    )
    parser.add_argument(
        "--latents-train",
        default=str(ROOT / "outputs/latents/latents_train.pt"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = load_app(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.app = app

    info = app.info
    print(
        f"Loaded {info['checkpoint']} "
        f"(epoch {info['epoch']}, {info['params']:,} params) on {info['device']}",
        flush=True,
    )
    print(f"Open http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
