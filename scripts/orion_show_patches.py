#!/usr/bin/env python
"""Show what a model actually sees: sampled H&E / target pairs from a patch root.

    python scripts/orion_show_patches.py --manifest patches/manifest.csv \
        --out /data/jupyter/orion_vis/orion_patches.png --n 6

Top row: the H&E patches. Second row: any-marker union over the H&E.
Below: for two patches, the 19 target channels individually.
"""

from __future__ import annotations

import argparse
import csv
import os
import random

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402


def load_pair(row) -> tuple[np.ndarray, np.ndarray]:
    he = np.asarray(Image.open(row["he_path"]).convert("RGB"))
    with np.load(row["mif_path"]) as f:
        tgt = f["arr"]
    if tgt.ndim == 2:
        tgt = tgt[None]
    return he, tgt.astype(bool)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest)))
    rng = random.Random(args.seed)
    rows = rng.sample(rows, min(args.n, len(rows)))
    names = [r["slide_id"] for r in rows]
    he0, t0 = load_pair(rows[0])
    chans = [
        (t0[c].mean(), f"ch{c}") for c in range(t0.shape[0])
    ]

    pairs = [load_pair(r) for r in rows]
    p = pairs[0][0].shape[0]

    fig = plt.figure(figsize=(3.0 * len(pairs), 6.6))
    gs = fig.add_gridspec(2, len(pairs), hspace=0.08, wspace=0.05)
    for i, (he, tgt) in enumerate(pairs):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(he)
        ax.set_title(f"{names[i]}  {int(tgt.any(0).sum())}/{p*p} px", fontsize=8)
        ax.axis("off")
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(he)
        ax.imshow(np.ma.masked_where(~tgt.any(0), tgt.any(0)), cmap="autumn", alpha=0.5)
        ax.axis("off")
    fig.suptitle("H&E and the 19-channel cell-positivity target (any-marker overlay)", fontsize=10)
    fig.savefig(args.out, dpi=120, facecolor="white")
    plt.close(fig)

    # per-channel view for two patches
    k = min(2, len(pairs))
    ncol = 7
    nrow = int(np.ceil(19 * k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.2 * nrow), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    for i in range(k):
        he, tgt = pairs[i]
        for c in range(tgt.shape[0]):
            j = i * tgt.shape[0] + c
            a = axes[j // ncol][j % ncol]
            a.imshow(he)
            a.imshow(np.ma.masked_where(~tgt[c], tgt[c]), cmap="spring", alpha=0.6)
            a.set_title(f"{names[i]} ch{c} {tgt[c].mean()*100:.1f}%", fontsize=7)
    fig.suptitle("per-channel targets for two patches", fontsize=10)
    fig.tight_layout()
    out2 = os.path.splitext(args.out)[0] + "_channels.png"
    fig.savefig(out2, dpi=120, facecolor="white")
    print(f"wrote {args.out} and {out2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
