#!/usr/bin/env python
"""Render Orion-CRC raw inputs as viewable images.

Produces, for one patient directory:

  <out>/<slide>_00_he_overview.jpg      brightfield thumbnail (pyramid level)
  <out>/<slide>_01_cells.png            every cell, coloured by marker positivity
  <out>/<slide>_02_marker_density.png   per-marker positive-cell density over the section
  <out>/<slide>_03_mask.png             label-mask thumbnail (if mask present)
  <out>/<slide>_04_window_<y>_<x>.png   H&E crop + mask + per-marker cell paint
  <out>/<slide>_stats.csv               per-marker Otsu threshold / positive fraction

Only the columns it needs are read from the quantification CSV, so a 1 GB
table is fine on an 8 GB box.

    python scripts/orion_inspect.py --raw RAW_DIR --out OUT_DIR [--window-y Y --window-x X]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmed.patchops import otsu_threshold  # noqa: E402
from scripts.orion_prepare import find_inputs, load_cell_table  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

CMAP = ListedColormap(
    [
        (0.85, 0.10, 0.10),
        (0.95, 0.55, 0.05),
        (0.95, 0.85, 0.10),
        (0.15, 0.75, 0.25),
        (0.10, 0.65, 0.85),
        (0.35, 0.25, 0.85),
        (0.80, 0.20, 0.80),
    ]
)


def _downsample_level(tif, target_max: int = 4096):
    """Coarsest pyramid level whose long side is still >= target_max."""
    best = tif.series[0].levels[-1]
    for lv in tif.series[0].levels:
        if max(lv.shape[:2]) >= target_max:
            best = lv
        else:
            break
    return best


def he_thumbnail(he_path: str, out_png: str, target_max: int = 4096) -> tuple:
    import tifffile
    from PIL import Image

    with tifffile.TiffFile(he_path) as t:
        lv = _downsample_level(t, target_max)
        img = lv.asarray()
    Image.fromarray(img).save(out_png, quality=90)
    return img.shape[:2], lv.shape[:2]


def mask_thumbnail(mask_path: str, he_png: str, out_png: str,
                   target_max: int = 2048) -> None:
    """Coverage of the cell mask over the H&E (green where a cell is labelled)."""
    import tifffile
    from PIL import Image

    with tifffile.TiffFile(mask_path) as t:
        levels = [lv for s in t.series for lv in s.levels]
        big = [lv for lv in levels if max(lv.shape[:2]) >= target_max]
        lv = min(big, key=lambda l: max(l.shape[:2])) if big else max(
            levels, key=lambda l: max(l.shape[:2])
        )
        lab = lv.asarray().astype(np.int64)
    print(f"    mask level {lab.shape}")
    he = np.asarray(Image.open(he_png).convert("RGB").resize((lab.shape[1], lab.shape[0])))
    out = he.copy()
    covered = lab > 0
    out[covered] = (0.45 * he[covered] + 0.55 * np.array([0, 220, 80])).astype(np.uint8)
    Image.fromarray(out).save(out_png)


def mask_window_overlay(he_path: str, mask_path: str, y0: int, x0: int,
                        size: int, out_png: str) -> None:
    """Level-0 window: H&E with every segmented cell outlined in red."""
    import tifffile
    import zarr
    from PIL import Image

    with tifffile.TiffFile(he_path) as t:
        z = zarr.open(t.aszarr(level=0), mode="r")
        he = np.asarray(z[y0 : y0 + size, x0 : x0 + size])
    with tifffile.TiffFile(mask_path) as t:
        z = zarr.open(t.aszarr(level=0), mode="r")
        lab = np.asarray(z[y0 : y0 + size, x0 : x0 + size])
    edge = np.zeros(lab.shape, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge &= lab > 0
    out = he.copy()
    out[edge] = (220, 30, 30)
    Image.fromarray(out).save(out_png)
    print(f"    mask window {lab.shape}, {int(len(np.unique(lab))-1)} cells")


def marker_stats(df: pd.DataFrame, markers: list[str]) -> pd.DataFrame:
    rows = []
    for m in markers:
        v = np.log1p(np.clip(df[m].to_numpy(np.float32), 0, None))
        t = otsu_threshold(v)
        pos = v > t
        rows.append(
            {
                "marker": m,
                "otsu_log1p": float(t),
                "pos_frac": float(pos.mean()),
                "pos_cells": int(pos.sum()),
                "mean_log1p": float(v.mean()),
                "p99_log1p": float(np.percentile(v, 99)),
            }
        )
    return pd.DataFrame(rows)


def plot_cells(df, lut, markers, out_png, title, bg_he=None, bg_extent=None):
    """Sparse scatter of all cells, one panel per marker, on a greyscale H&E."""
    n = len(markers)
    ncol = min(7, n)
    nrow = int(np.ceil(n / ncol))
    fw = 3.0 * ncol
    fh = 3.0 * nrow * (df["Y_centroid"].max() / max(df["X_centroid"].max(), 1))
    fh = max(fh, 2.6 * nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=(fw, fh), squeeze=False)
    sub = df.iloc[:: max(1, len(df) // 400_000)]
    xs = sub["X_centroid"].to_numpy()
    ys = sub["Y_centroid"].to_numpy()
    ids = sub["CellID"].to_numpy().astype(np.int64)
    for i, m in enumerate(markers):
        ax = axes[i // ncol][i % ncol]
        if bg_he is not None:
            ax.imshow(bg_he, cmap="gray", extent=bg_extent, interpolation="bilinear")
        pos = lut[ids, i] > 0
        ax.scatter(xs[pos], ys[pos], s=0.15, lw=0, c="#d62728", rasterized=True)
        frac = pos.mean()
        ax.set_title(f"{m}\n{frac*100:.1f}% pos", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.invert_yaxis()
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, facecolor="white")
    plt.close(fig)


def plot_density(df, lut, markers, he_img, out_png, shape, title):
    """Per-marker positive-cell count on a coarse grid, next to the H&E."""
    gh, gw = 48, max(8, int(round(48 * shape[1] / shape[0])))
    H, W = shape
    ys = (df["Y_centroid"].to_numpy() / H * gh).astype(int).clip(0, gh - 1)
    xs = (df["X_centroid"].to_numpy() / W * gw).astype(int).clip(0, gw - 1)
    ids = df["CellID"].to_numpy().astype(np.int64)
    cellcnt = np.bincount(ys * gw + xs, minlength=gh * gw).reshape(gh, gw)
    n = len(markers)
    ncol = 7
    nrow = int(np.ceil((n + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.6 * nrow), squeeze=False)
    ax = axes[0][0]
    ax.imshow(he_img, interpolation="bilinear")
    ax.set_title("H&E", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    vmax = np.percentile(cellcnt, 99)
    for i, m in enumerate(markers):
        k = i + 1
        a = axes[k // ncol][k % ncol]
        pos = lut[ids, i] > 0
        dens = np.bincount(ys[pos] * gw + xs[pos], minlength=gh * gw).reshape(gh, gw)
        a.imshow(he_img, cmap="gray", alpha=1.0, interpolation="bilinear")
        a.imshow(dens, cmap="magma", alpha=0.75, vmax=vmax, interpolation="nearest")
        a.set_title(f"{m}  {pos.mean()*100:.1f}%", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    for j in range(n + 1, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, facecolor="white")
    plt.close(fig)


def window_view(he_path, mask_path, df, lut, markers, y0, x0, size, out_png, title):
    import tifffile
    import zarr

    with tifffile.TiffFile(he_path) as t:
        z = zarr.open(t.aszarr(level=0), mode="r")
        he = np.asarray(z[y0 : y0 + size, x0 : x0 + size])

    sub = df[
        (df["Y_centroid"] >= y0)
        & (df["Y_centroid"] < y0 + size)
        & (df["X_centroid"] >= x0)
        & (df["X_centroid"] < x0 + size)
    ]
    yy = (sub["Y_centroid"].to_numpy() - y0).astype(int)
    xx = (sub["X_centroid"].to_numpy() - x0).astype(int)
    ids = sub["CellID"].to_numpy().astype(np.int64)
    rad = np.sqrt(np.clip(sub["Area"].to_numpy(), 4, 1e4) / np.pi).round().astype(int).clip(2, 40)

    mask_crop = None
    if mask_path:
        import zarr

        with tifffile.TiffFile(mask_path) as tm:
            z = zarr.open(tm.aszarr(level=0), mode="r")
            mask_crop = np.asarray(z[y0 : y0 + size, x0 : x0 + size])

    canvas = np.zeros((len(markers), size, size), np.uint8)
    for i in range(len(markers)):
        pos = lut[ids, i] > 0
        for y, x, r in zip(yy[pos], xx[pos], rad[pos]):
            y0_, y1_ = max(0, y - r), min(size, y + r + 1)
            x0_, x1_ = max(0, x - r), min(size, x + r + 1)
            canvas[i, y0_:y1_, x0_:x1_] = 255

    ncol = 7
    panels = 2 + len(markers) + (1 if mask_crop is not None else 0)
    nrow = int(np.ceil(panels / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.6 * nrow), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    ax = axes[0][0]
    ax.imshow(he); ax.set_title(f"H&E  ({y0},{x0}) {size}px", fontsize=8)
    ax = axes[0][1]
    ax.imshow(he)
    ax.imshow(canvas.max(0), cmap="Reds", alpha=0.55)
    ax.set_title("any marker", fontsize=8)
    k = 2
    if mask_crop is not None:
        ax = axes[0][k]
        ax.imshow(mask_crop > 0, cmap="gray")
        ax.set_title("cell mask", fontsize=8)
        k += 1
    for i, m in enumerate(markers):
        a = axes[k // ncol][k % ncol]
        a.imshow(he)
        a.imshow(np.ma.masked_where(canvas[i] == 0, canvas[i]), cmap="autumn", alpha=0.65)
        a.set_title(m, fontsize=8)
        k += 1
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-y", type=int, default=-1)
    ap.add_argument("--window-x", type=int, default=-1)
    ap.add_argument("--window-size", type=int, default=1024)
    ap.add_argument("--he-level-max", type=int, default=4096)
    ap.add_argument("--skip-cells", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    slide = os.path.basename(os.path.normpath(args.raw))
    t0 = time.time()

    he_path, mask_path, table_path = find_inputs(args.raw, require=False)
    if he_path is None:
        raise SystemExit(f"no H&E in {args.raw}")
    marker_file = os.path.join(args.raw, "markers.csv")
    markers = (
        [l.strip() for l in open(marker_file, encoding="utf-8") if l.strip()]
        if os.path.exists(marker_file)
        else []
    )
    print(f"[{slide}] markers={len(markers)} he={os.path.basename(he_path)} mask={bool(mask_path)}")

    he_png = os.path.join(args.out, f"{slide}_00_he_overview.jpg")
    if not os.path.exists(he_png):
        he_thumbnail(he_path, he_png, args.he_level_max)
        print(f"  he overview -> {he_png}  ({time.time()-t0:.0f}s)")

    from PIL import Image

    he_img = np.asarray(Image.open(he_png))
    H, W = 57360, 78417
    try:
        import tifffile

        with tifffile.TiffFile(he_path) as t:
            H, W = t.series[0].levels[0].shape[:2]
    except Exception:
        pass

    if mask_path:
        m_png = os.path.join(args.out, f"{slide}_03_mask.png")
        if not os.path.exists(m_png):
            mask_thumbnail(mask_path, he_png, m_png)
            print(f"  mask coverage -> {m_png}  ({time.time()-t0:.0f}s)")
        # A level-0 window of cell outlines, centred on tissue.
        wp = os.path.join(args.out, f"{slide}_03b_mask_window.png")
        if not os.path.exists(wp):
            tissue = he_img.reshape(-1, he_img.shape[-1]).mean(1) < 235
            yy, xx = np.nonzero(tissue.reshape(he_img.shape[:2]))
            if len(yy):
                cy = int(np.median(yy) / he_img.shape[0] * H) - args.window_size // 2
                cx = int(np.median(xx) / he_img.shape[1] * W) - args.window_size // 2
            else:
                cy, cx = H // 2, W // 2
            mask_window_overlay(he_path, mask_path, max(0, cy), max(0, cx),
                                args.window_size, wp)
            print(f"  mask window -> {wp}  ({time.time()-t0:.0f}s)")

    if table_path and not args.skip_cells:
        df, csv_markers = load_cell_table(
            table_path, extra=["X_centroid", "Y_centroid", "Area"]
        )
        if not markers:
            markers = csv_markers
        missing = [m for m in markers if m not in df.columns]
        if missing:
            raise SystemExit(f"markers.csv names missing from {table_path}: {missing}")
        print(f"  cells={len(df):,}  ({time.time()-t0:.0f}s)")
        stats = marker_stats(df, markers)
        stats.to_csv(os.path.join(args.out, f"{slide}_stats.csv"), index=False)
        print(stats.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        lut = np.zeros((int(df["CellID"].max()) + 1, len(markers)), np.uint8)
        for i, m in enumerate(markers):
            v = np.log1p(np.clip(df[m].to_numpy(np.float32), 0, None))
            lut[df["CellID"].to_numpy(np.int64)[v > otsu_threshold(v)], i] = 255

        p = os.path.join(args.out, f"{slide}_01_cells.png")
        if not os.path.exists(p):
            plot_cells(df, lut, markers, p, f"{slide}: cells coloured by marker positivity")
            print(f"  cell scatter -> {p}  ({time.time()-t0:.0f}s)")

        p = os.path.join(args.out, f"{slide}_02_marker_density.png")
        if not os.path.exists(p):
            plot_density(df, lut, markers, he_img, p, (H, W),
                         f"{slide}: positive-cell density per marker")
            print(f"  density map -> {p}  ({time.time()-t0:.0f}s)")

        wy, wx = args.window_y, args.window_x
        if wy < 0 or wx < 0:
            cx, cy = df["X_centroid"].median(), df["Y_centroid"].median()
            quad = df[
                (df["X_centroid"] > cx) & (df["Y_centroid"] < cy)
            ]
            wy, wx = int(quad["Y_centroid"].median()), int(quad["X_centroid"].median())
            wy -= args.window_size // 2
            wx -= args.window_size // 2
        p = os.path.join(args.out, f"{slide}_04_window_{wy}_{wx}.png")
        if not os.path.exists(p):
            window_view(
                he_path, mask_path, df, lut, markers, wy, wx, args.window_size, p,
                f"{slide}: {args.window_size}px window at y={wy} x={wx}",
            )
            print(f"  window view -> {p}  ({time.time()-t0:.0f}s)")

    print(f"done in {time.time()-t0:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
