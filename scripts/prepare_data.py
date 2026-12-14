#!/usr/bin/env python
"""Build a patch manifest from paired H&E and mIF sources.

This is the step that decides how much supervision you actually get, and it is
where the reference pipeline loses most of its data: of ~417k candidate tile
pairs, only ~49k survive registration QC (about 12%). Treat the numbers this
script prints as the most important result of the day.

Modes
-----
``--mode tile``   Cut both sources into aligned patches at a common pixel size.
                  Use when the mIF is already registered to the H&E (e.g. the
                  vendor delivered them co-registered).
``--mode qc``     Verify an existing patch list: recompute the H&E/mIF nucleus
                  overlap and drop failures, rewriting the manifest.

Registration itself is deliberately *not* reimplemented here. VALIS handles
whole-slide rigid + non-rigid + micro registration and is the reference choice;
call it as a preprocessing step and point ``--mode tile`` at its output.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from mmed.data import binarize_mif, tissue_fraction


def load_rgb(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        return arr.astype(np.uint8)
    from PIL import Image

    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def load_mif(path: str) -> np.ndarray:
    """Load a mIF stack as float32 (C, H, W) in [0, 1], scaled by dtype.

    Never by the observed maximum: that would rescale each slide to its own
    brightest pixel and make intensities incomparable across slides.
    """
    if path.endswith(".npz"):
        with np.load(path) as f:
            raw = f["arr"]
    elif path.endswith(".npy"):
        raw = np.load(path)
    else:
        from PIL import Image

        with Image.open(path) as im:
            raw = np.array(im)
        if raw.ndim == 3:
            raw = np.transpose(raw, (2, 0, 1))
    if raw.ndim == 2:
        raw = raw[None]
    if raw.dtype == np.uint8:
        arr = raw.astype(np.float32) / 255.0
    elif raw.dtype == np.uint16:
        arr = raw.astype(np.float32) / 65535.0
    else:
        arr = raw.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / (65535.0 if arr.max() > 255.0 else 255.0)
    return np.clip(arr, 0.0, 1.0)


def tile_mode(args) -> list[dict]:
    pairs = []
    with open(args.pairs) as f:
        for row in csv.DictReader(f):
            pairs.append(row)

    rows: list[dict] = []
    p = args.patch_size
    for pair in pairs:
        he = load_rgb(pair["he_path"])
        mif = load_mif(pair["mif_path"])
        if he.shape[:2] != mif.shape[1:]:
            print(
                f"  SKIP {pair['he_path']}: H&E {he.shape[:2]} vs mIF "
                f"{mif.shape[1:]} -- not co-registered, run VALIS first"
            )
            continue
        if mif.shape[0] != args.channels:
            print(f"  SKIP {pair['he_path']}: {mif.shape[0]} channels != {args.channels}")
            continue

        h, w = he.shape[:2]
        n_h, n_w = h // p, w // p
        kept = 0
        for iy in range(n_h):
            for ix in range(n_w):
                y, x = iy * p, ix * p
                he_p = he[y : y + p, x : x + p]
                mif_p = mif[:, y : y + p, x : x + p]
                if tissue_fraction(he_p) < args.min_tissue:
                    continue
                bin_p = binarize_mif(mif_p, per_channel=True)
                if bin_p.sum() < args.min_activation:
                    continue
                stem = f"{pair['slide_id']}_{iy:04d}_{ix:04d}"
                out_dir = os.path.join(args.out, pair["split"], pair["slide_id"])
                os.makedirs(out_dir, exist_ok=True)
                he_out = os.path.join(out_dir, f"{stem}_he.npy")
                mif_out = os.path.join(out_dir, f"{stem}_mif.npy")
                np.save(he_out, he_p)
                np.save(mif_out, mif_p)
                rows.append(
                    {
                        "he_path": he_out,
                        "mif_path": mif_out,
                        "split": pair["split"],
                        "slide_id": pair["slide_id"],
                        "cancer_type": pair.get("cancer_type", ""),
                    }
                )
                kept += 1
        print(f"  {pair['slide_id']}: {kept} patches from {n_h}x{n_w} tiles")
        if args.drop_source_after:
            # Sources are 100k x 100k WSIs; keeping them around defeats the
            # point of tiling.
            for k in ("he_path", "mif_path"):
                try:
                    os.remove(pair[k])
                except OSError:
                    pass
    return rows


def qc_mode(args) -> tuple[list[dict], int]:
    """Re-check a manifest and drop patch pairs with poor nucleus overlap."""
    rows_in: list[dict] = []
    with open(args.manifest) as f:
        rows_in = list(csv.DictReader(f))

    kept, dropped = [], 0
    for row in rows_in:
        he = load_rgb(row["he_path"])
        mif = load_mif(row["mif_path"])
        # Cheap proxy for the reference's StarDist-Dice check: compare the
        # dark-pixel mask of H&E against the thresholded nuclear channel.
        he_nuc = (he.astype(np.float32).mean(-1) < 140).astype(np.float32)
        mif_nuc = (mif[0] > 0.5).astype(np.float32)
        if he_nuc.sum() == 0 or mif_nuc.sum() == 0:
            dropped += 1
            continue
        inter = float((he_nuc * mif_nuc).sum())
        dice = 2 * inter / (he_nuc.sum() + mif_nuc.sum())
        if dice < args.min_dice:
            dropped += 1
            continue
        row["nucleus_dice"] = f"{dice:.4f}"
        kept.append(row)
    return kept, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tile", "qc"], default="tile")
    ap.add_argument("--out", default="data/patches")
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--channels", type=int, default=21)
    ap.add_argument("--min-tissue", type=float, default=0.05)
    ap.add_argument("--min-activation", type=int, default=16)
    ap.add_argument("--pairs", default="", help="CSV: he_path,mif_path,slide_id,split[,cancer_type]")
    ap.add_argument("--manifest", default="", help="existing manifest for --mode qc")
    ap.add_argument("--min-dice", type=float, default=0.2)
    ap.add_argument("--drop-source-after", action="store_true")
    args = ap.parse_args()

    if args.mode == "tile":
        if not args.pairs:
            ap.error("--pairs is required for --mode tile")
        rows = tile_mode(args)
        out_csv = os.path.join(args.out, "manifest.csv")
    else:
        if not args.manifest:
            ap.error("--manifest is required for --mode qc")
        rows, dropped = qc_mode(args)
        print(f"qc: kept {len(rows)}, dropped {dropped}")
        out_csv = os.path.join(
            os.path.dirname(args.manifest), "manifest_qc.csv"
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        by_split: dict[str, int] = {}
        for r in rows:
            by_split[r["split"]] = by_split.get(r["split"], 0) + 1
        by_slide = len({r["slide_id"] for r in rows})
        print(f"\nwrote {len(rows)} patches across {by_slide} slides -> {out_csv}")
        for k, v in sorted(by_split.items()):
            print(f"  {k:6s} {v:8d}")
    else:
        print("no patches written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
