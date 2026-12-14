#!/usr/bin/env python
"""Generate synthetic paired patches so the pipeline can be exercised offline.

Not a stand-in for real data: it draws tissue-like blobs and derives mIF
channels from them with marker-specific offsets and noise. What it *does*
verify is every shape contract, the Otsu path, the blank filter, and the whole
train/eval/infer loop -- which is where most first-run failures live.

    python scripts/make_demo_data.py --out data/demo --n-train 64 --n-val 16
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def make_patch(
    size: int, n_channels: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return (he uint8 [H,W,3], mif float32 [C,H,W])."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    # Background: white glass with a faint eosin tint.
    he = np.full((size, size, 3), 245.0, dtype=np.float32)
    he[..., 0] -= rng.uniform(0, 6)

    mif = np.zeros((n_channels, size, size), dtype=np.float32)

    n_cells = max(3, int(size * size / 900))
    for i in range(n_cells):
        cy = rng.uniform(0, size)
        cx = rng.uniform(0, size)
        r = rng.uniform(size * 0.02, size * 0.055)
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        nucleus = d2 < r * r
        cyto = (d2 < (r * 1.9) ** 2) & ~nucleus

        # H&E: haematoxylin-dark nuclei, eosin-pink cytoplasm.
        he[nucleus, 0] -= rng.uniform(90, 130)
        he[nucleus, 1] -= rng.uniform(110, 150)
        he[nucleus, 2] -= rng.uniform(40, 70)
        he[cyto, 0] += rng.uniform(10, 25)
        he[cyto, 1] -= rng.uniform(40, 70)
        he[cyto, 2] -= rng.uniform(40, 70)

        # Cell states: DAPI everywhere, then a random subset of markers.
        if n_channels > 0:
            mif[0][nucleus] = rng.uniform(0.75, 1.0)
        for c in range(1, n_channels):
            if rng.random() < 0.45:
                target = nucleus if c % 2 == 0 else cyto
                mif[c][target] = np.maximum(
                    mif[c][target], rng.uniform(0.55, 1.0)
                )

    # Blur the cytoplasm so it is not a perfect disc, and add sensor noise.
    mif = _soften(mif, rng)
    he = _soften(he.transpose(2, 0, 1), rng).transpose(1, 2, 0)
    he += rng.normal(0, 3.0, he.shape)
    mif += rng.normal(0, 0.04, mif.shape).astype(np.float32)

    if rng.random() < 0.15:  # occasional blank tile, exercises the filter
        he[:] = 250
        mif[:] = 0

    return np.clip(he, 0, 255).astype(np.uint8), np.clip(mif, 0, 1).astype(np.float32)


def _soften(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cheap 3x3 box blur via slicing (no scipy dependency)."""
    out = x.copy()
    if x.ndim == 3:
        for c in range(x.shape[0]):
            out[c] = _box(x[c])
    else:
        out = _box(x)
    return out


def _box(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1, mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--patch-size", type=int, default=64)
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--n-test", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", type=int, default=6, help="number of pseudo slides")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    rows = []

    plan = [("train", args.n_train), ("val", args.n_val), ("test", args.n_test)]
    for split, n in plan:
        for i in range(n):
            he, mif = make_patch(args.patch_size, args.channels, rng)
            slide_id = f"{split}_{i % args.splits:03d}"
            folder = os.path.join(args.out, split, slide_id)
            os.makedirs(folder, exist_ok=True)
            stem = f"patch_{i:05d}"
            he_path = os.path.join(folder, f"{stem}_he.npy")
            mif_path = os.path.join(folder, f"{stem}_mif.npy")
            np.save(he_path, he)
            np.save(mif_path, mif)
            rows.append(
                {
                    "he_path": he_path,
                    "mif_path": mif_path,
                    "split": split,
                    "slide_id": slide_id,
                    "cancer_type": "DEMO",
                }
            )

    manifest = os.path.join(args.out, "manifest.csv")
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} patches -> {manifest}")
    print(f"  patch size {args.patch_size}, {args.channels} channels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
