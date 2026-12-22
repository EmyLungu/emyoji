from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import torch
from PIL import Image

RAW = Path("data/raw/images")
AUDIT = Path("outputs/audit/rows.json")
OUT = Path("data/processed")
AUDIT_OUT = Path("outputs/audit")
OUT.mkdir(parents=True, exist_ok=True)
AUDIT_OUT.mkdir(parents=True, exist_ok=True)

SIZE = 64
VAL_FRAC = 0.10
SEED = 42

rows = json.loads(AUDIT.read_text())
by_sha = defaultdict(list)
for r in rows:
    by_sha[r["sha"]].append(r)

groups = sorted(by_sha.values(), key=lambda g: min(r["idx"] for r in g))
images, meta = [], []

for g in groups:
    rep = min(g, key=lambda r: r["idx"])
    im = Image.open(RAW / f"{rep['idx']:05d}.png").convert("RGB")
    im = im.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.uint8)
    images.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
    meta.append(
        {
            "image_id": rep["idx"],
            "sha": rep["sha"],
            "source_indices": sorted(r["idx"] for r in g),
            "texts": sorted({r["text"] for r in g if r["text"]}),
        }
    )

images = torch.stack(images)  # [N, 3, 64, 64], uint8
n = images.shape[0]

rng = np.random.default_rng(SEED)
perm = rng.permutation(n)
n_val = int(round(VAL_FRAC * n))
val_idx = sorted(perm[:n_val].tolist())
train_idx = sorted(perm[n_val:].tolist())

assert not (set(train_idx) & set(val_idx))
assert images.shape[1:] == (3, SIZE, SIZE)
assert images.dtype == torch.uint8

torch.save(images, OUT / "images_64.pt")
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2))
(OUT / "split.json").write_text(
    json.dumps(
        {
            "seed": SEED,
            "val_fraction": VAL_FRAC,
            "n_total": n,
            "train": train_idx,
            "val": val_idx,
        },
        indent=2,
    )
)


def save_grid(indices, path, cols=8, scale=2, k=64):
    if len(indices) > k:
        pick = [
            indices[int(i * (len(indices) - 1) / (k - 1))] for i in range(k)
        ]
    else:
        pick = indices
    tile = SIZE * scale
    rows_ = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows_ * tile), "white")
    for j, idx in enumerate(pick):
        arr = images[idx].permute(1, 2, 0).numpy()
        tile_im = Image.fromarray(arr).resize(
            (tile, tile), Image.Resampling.LANCZOS
        )
        sheet.paste(tile_im, ((j % cols) * tile, (j // cols) * tile))
    sheet.save(path)


save_grid(train_idx, AUDIT_OUT / "grid_64_train.png")
save_grid(val_idx, AUDIT_OUT / "grid_64_val.png")

f = images.float() / 255.0
print(
    json.dumps(
        {
            "source_rows": len(rows),
            "unique_images": n,
            "removed_exact_duplicates": len(rows) - n,
            "duplicate_groups": sum(len(g) > 1 for g in groups),
            "train": len(train_idx),
            "val": len(val_idx),
            "tensor_shape": list(images.shape),
            "pixel_mean_0_1": [
                round(x, 4) for x in f.mean(dim=(0, 2, 3)).tolist()
            ],
            "pixel_std_0_1": [
                round(x, 4) for x in f.std(dim=(0, 2, 3)).tolist()
            ],
            "images_with_multiple_labels": sum(
                len(m["texts"]) > 1 for m in meta
            ),
        },
        indent=2,
    )
)
