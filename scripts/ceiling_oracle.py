#!/usr/bin/env python
"""Information ceiling oracle: per-marker "what can H&E-observable morphology
predict?" analysis.

For each marker, the question is: given a cell's H&E-observable features only
(morphology from the nuclear mask, plus local cell density), how well can a
classifier predict marker positivity? This partitions the 19 markers into the
three information layers that drive the whole project:

    architecture    morphology alone is predictive  (epithelium/stroma/nuclei)
    spatial-prior   morphology isn't, +density is   (immune lineages clustering)
    identity-blind  neither is                       (FOXP3 within T cells)

Lower bound = trivial (majority-class) F1. The gap between ceiling and trivial
is "how much H&E actually encodes for this marker".

    python scripts/ceiling_oracle.py \
        --train-raw RAW/CRC01 RAW/CRC06 --test-raw RAW/CRC08 \
        --out /mnt/..../mmed-orion/analysis/ceiling
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmed.patchops import otsu_threshold  # noqa: E402
from scripts.orion_prepare import META_COLUMNS, find_inputs  # noqa: E402

# Feature columns (marker-independent). Everything here is H&E-observable:
# shape comes from the nuclear mask; density from centroids.
MORPH_FEATS = [
    "Area", "MajorAxisLength", "MinorAxisLength", "Eccentricity",
    "Solidity", "Extent",
]


def load_cells(raw: str, markers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(features, marker_intensity) matrices for one slide's cells."""
    import pandas as pd

    _, _, table_path = find_inputs(raw, require=False)
    if table_path is None:
        raise SystemExit(f"no cell table in {raw}")
    cols = MORPH_FEATS + ["X_centroid", "Y_centroid"] + markers
    df = pd.read_csv(table_path, usecols=["CellID"] + cols)
    X = df[MORPH_FEATS].to_numpy(np.float64)
    Y = np.log1p(np.clip(df[markers].to_numpy(np.float32), 0, None))
    xy = df[["X_centroid", "Y_centroid"]].to_numpy(np.float64)
    return X, Y, xy


def add_density(xy: np.ndarray, bins: int = 512, sigma: float = 2.0) -> np.ndarray:
    """Smoothed local cell density as a (n, 1) spatial-prior feature."""
    H, xedges, yedges = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins)
    H = gaussian_filter(H, sigma=sigma)
    xb = np.clip(np.digitize(xy[:, 0], xedges) - 1, 0, bins - 1)
    yb = np.clip(np.digitize(xy[:, 1], yedges) - 1, 0, bins - 1)
    return H[xb, yb][:, None].astype(np.float64)


def trivial_f1(y: np.ndarray) -> float:
    """F1 of always predicting the majority class."""
    p = float(y.mean())
    if p > 0.5:
        return 2 * p / (1 + p)  # all-positive
    return 0.0  # all-negative -> no true positives


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-raw", nargs="+", required=True)
    ap.add_argument("--test-raw", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--y-samples", type=int, default=0, help="subsample cells (0=all)")
    args = ap.parse_args()

    markers = [
        l.strip() for l in open(os.path.join(args.train_raw[0], "markers.csv"))
        if l.strip()
    ]
    os.makedirs(args.out, exist_ok=True)

    print(f"markers={len(markers)}  train={args.train_raw}  test={args.test_raw}")

    # Load + concatenate train cells
    Xtr_parts, Ytr_parts, xytr_parts = [], [], []
    for raw in args.train_raw:
        X, Y, xy = load_cells(raw, markers)
        Xtr_parts.append(X); Ytr_parts.append(Y); xytr_parts.append(xy)
    Xtr = np.vstack(Xtr_parts); Ytr = np.vstack(Ytr_parts); xytr = np.vstack(xytr_parts)

    Xte_parts, Yte_parts, xyte_parts = [], [], []
    for raw in args.test_raw:
        X, Y, xy = load_cells(raw, markers)
        Xte_parts.append(X); Yte_parts.append(Y); xyte_parts.append(xy)
    Xte = np.vstack(Xte_parts); Yte = np.vstack(Yte_parts); xyte = np.vstack(xyte_parts)

    if args.y_samples:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(Xtr), min(args.y_samples, len(Xtr)), replace=False)
        Xtr, Ytr = Xtr[idx], Ytr[idx]

    print(f"train cells={len(Xtr):,}  test cells={len(Xte):,}")

    # standardize features on train, apply to test
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    Xtr_den = add_density(xytr)
    Xte_den = add_density(xyte)
    Xtr_full = np.concatenate([Xtr, Xtr_den], axis=1)
    Xte_full = np.concatenate([Xte, Xte_den], axis=1)

    rows = []
    for c, m in enumerate(markers):
        ytr = (Ytr[:, c] > otsu_threshold(Ytr[:, c])).astype(np.int64)
        yte = (Yte[:, c] > otsu_threshold(Yte[:, c])).astype(np.int64)
        tri = trivial_f1(yte)

        out = {"marker": m, "pos_rate_train": float(ytr.mean()),
               "trivial_f1": tri}

        for name, feat_tr, feat_te in [("morph", Xtr, Xte),
                                       ("morph_density", Xtr_full, Xte_full)]:
            clf = HistGradientBoostingClassifier(
                max_iter=120, max_leaf_nodes=31, learning_rate=0.1,
                early_stopping=False, random_state=0,
            )
            # balance via sample weight (handle rare markers)
            pos_w = 0.5 / max(ytr.mean(), 1e-6)
            neg_w = 0.5 / max(1 - ytr.mean(), 1e-6)
            sw = np.where(ytr == 1, pos_w, neg_w)
            clf.fit(feat_tr, ytr, sample_weight=sw)
            pred = clf.predict(feat_te)
            out[f"ceiling_{name}_f1"] = float(f1_score(yte, pred))

        # layer assignment (documented heuristic)
        g_morph = out["ceiling_morph_f1"] - tri
        g_den = out["ceiling_morph_density_f1"] - tri
        if g_den < 0.05:
            layer = "identity-blind"
        elif g_morph < 0.05:
            layer = "spatial-prior"
        else:
            layer = "architecture"
        out["gain_morph"] = g_morph
        out["gain_density"] = g_den
        out["layer"] = layer
        rows.append(out)
        print(f"{m:12s} pos={ytr.mean():5.1%} trivial={tri:4.3f} "
              f"morph={out['ceiling_morph_f1']:4.3f} "
              f"+dens={out['ceiling_morph_density_f1']:4.3f} -> {layer}",
              flush=True)

    with open(os.path.join(args.out, "ceiling.json"), "w") as f:
        json.dump({"markers": markers, "rows": rows}, f, indent=2)
    print(f"wrote {args.out}/ceiling.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())