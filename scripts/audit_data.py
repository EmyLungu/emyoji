from typing import Any, cast
from pathlib import Path
from collections import Counter, defaultdict
import hashlib, io, json

import numpy as np
from PIL import Image
from datasets import load_dataset

OUT = Path("outputs/audit")
RAW = Path("data/raw/images")
OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)


def dhash64(im: Image.Image, size: int = 8) -> int:
    g = np.asarray(
        im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS),
        dtype=np.int16,
    )
    bits = (g[:, 1:] > g[:, :-1]).reshape(-1)
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


ds = load_dataset("valhalla/emoji-dataset", split="train")
rows = []


for i, ex in enumerate(ds):
    row = cast(dict[str, Any], ex)
    orig = row["image"]
    if not isinstance(orig, Image.Image):
        orig = Image.open(io.BytesIO(orig["bytes"]))
    mode = orig.mode

    if orig.mode == "RGBA":
        bg = Image.new("RGBA", orig.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, orig).convert("RGB")
    else:
        im = orig.convert("RGB")

    arr = np.asarray(im)
    fg = (arr < 245).any(axis=2)
    ys, xs = np.where(fg)
    if len(xs) == 0:
        bbox = (0, 0, im.width, im.height)
    else:
        bbox = (
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        )

    corners = np.concatenate(
        [
            arr[:4, :4].reshape(-1, 3),
            arr[:4, -4:].reshape(-1, 3),
            arr[-4:, :4].reshape(-1, 3),
            arr[-4:, -4:].reshape(-1, 3),
        ]
    )

    text = row.get("text") or ""
    rows.append(
        {
            "idx": i,
            "text": text,
            "w": im.width,
            "h": im.height,
            "mode": mode,
            "bbox": bbox,
            "sha": hashlib.sha256(arr.tobytes()).hexdigest(),
            "dhash": dhash64(im),
            "corner_rgb": corners.mean(0).round(1).tolist(),
            "fg_frac": float(fg.mean()),
        }
    )
    im.save(RAW / f"{i:05d}.png")

by_sha = defaultdict(list)
for r in rows:
    by_sha[r["sha"]].append(r["idx"])
exact_groups = [v for v in by_sha.values() if len(v) > 1]

parent = list(range(len(rows)))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra


for i in range(len(rows)):
    hi = rows[i]["dhash"]
    for j in range(i + 1, len(rows)):
        if (hi ^ rows[j]["dhash"]).bit_count() <= 6:
            union(i, j)

clusters = defaultdict(list)
for i in range(len(rows)):
    clusters[find(i)].append(i)
near_groups = [v for v in clusters.values() if len(v) > 1]

labels = Counter(r["text"] for r in rows)
sides = [
    max(r["bbox"][2] - r["bbox"][0], r["bbox"][3] - r["bbox"][1]) for r in rows
]

summary = {
    "n_images": len(rows),
    "sizes": Counter((r["w"], r["h"]) for r in rows).most_common(),
    "modes": Counter(r["mode"] for r in rows).most_common(),
    "unique_labels": len(labels),
    "labels_with_1_image": sum(1 for v in labels.values() if v == 1),
    "top_labels": labels.most_common(15),
    "exact_duplicate_groups": len(exact_groups),
    "exact_duplicate_images": sum(len(v) for v in exact_groups),
    "near_duplicate_groups": len(near_groups),
    "near_duplicate_images": sum(len(v) for v in near_groups),
    "largest_near_group": max([len(v) for v in near_groups], default=1),
    "bbox_side_px_percentiles_5_50_95": np.percentile(sides, [5, 50, 95])
    .round(1)
    .tolist(),
    "mean_fg_fraction": round(float(np.mean([r["fg_frac"] for r in rows])), 3),
    "mean_corner_rgb": np.mean([r["corner_rgb"] for r in rows], axis=0)
    .round(1)
    .tolist(),
    "near_groups_detail": [
        v[:10] for v in sorted(near_groups, key=len, reverse=True)[:5]
    ],
}

(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
(OUT / "rows.json").write_text(json.dumps(rows, indent=2))

rng = np.random.default_rng(0)
pick = rng.choice(len(rows), size=min(64, len(rows)), replace=False)
thumb = 128
sheet = Image.new("RGB", (8 * thumb, 8 * thumb), "white")
for k, idx in enumerate(pick):
    im = Image.open(RAW / f"{idx:05d}.png").resize(
        (thumb, thumb), Image.Resampling.LANCZOS
    )
    sheet.paste(im, ((k % 8) * thumb, (k // 8) * thumb))
sheet.save(OUT / "grid.png")

print(json.dumps(summary, indent=2))
