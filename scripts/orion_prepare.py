#!/usr/bin/env python
"""Build paired H&E -> cell-positivity patches from the Orion-CRC release.

Orion-CRC ships four artefacts per patient
(``s3://lin-2023-orion-crc/data/CRCxx/``):

    * 19-channel mIF WSI (16-bit, 60-150 GiB)        -- NOT used here
    * H&E registered to the mIF pixel grid (OME-TIFF) -- ``*_he_path``
    * single-cell label mask (OME-TIFF, int32)        -- target raster
    * single-cell quantification table (CSV)          -- per-cell positivity

The mIF stack is ~100 GiB per slide, which the cluster egress cannot carry.
The supervision is therefore reconstructed at the granularity the reference
method actually scores -- cells: each cell is called positive/negative per
marker with a per-marker Otsu threshold on log1p intensity, and the binary
cell map is rasterised through the vendor mask. The result is the same dense
(C, H, W) target the rest of the repo consumes.

Outputs, per kept patch::

    <out>/<split>/<slide>/<slide>_<iy>_<ix>_he.jpg     uint8 RGB, JPEG q=92
    <out>/<split>/<slide>/<slide>_<iy>_<ix>_mif.npz   (C, p, p) uint8 {0, 255}

plus ``<out>/manifest_<split>.csv`` (he_path,mif_path,split,slide_id,source)
and ``<out>/stats/<slide>.json``.

The images are read through ``tifffile.aszarr`` so only the 1024-px tiles that
cover a horizontal band are decoded; a 57k x 78k slide never fits in memory.

    python scripts/orion_prepare.py --raw raw/CRC01 --out patches \
        --split train --slide-id CRC01 --stride 512
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

from mmed.patchops import otsu_threshold, tissue_fraction

# Non-marker columns of the Orion single-cell table.
META_COLUMNS = {
    "CellID",
    "X_centroid",
    "Y_centroid",
    "Area",
    "MajorAxisLength",
    "MinorAxisLength",
    "Eccentricity",
    "Solidity",
    "Extent",
    "Orientation",
}


def find_inputs(
    raw: str, require: bool = True
) -> tuple[str | None, str | None, str | None]:
    """Locate the H&E, the cell mask and the single-cell table in ``raw``.

    ``.parts`` sidecars left by scripts/orion_download.py are ignored. With
    ``require=False`` a missing piece comes back as None so viewers can render
    whatever has finished downloading.
    """

    def glob1(pattern: str) -> list[str]:
        return [
            p
            for p in sorted(glob.glob(os.path.join(raw, pattern)))
            if not p.endswith(".parts")
        ]

    he = glob1("*-registered.ome.tif*")
    mask = glob1("*-mask.ome.tif*")
    tables = [p for p in glob1("*.csv") if os.path.basename(p) != "markers.csv"]
    if require and (len(he) != 1 or len(mask) != 1 or len(tables) != 1):
        raise SystemExit(
            f"expected exactly one H&E, one mask and one cell table in {raw}; "
            f"got he={he} mask={mask} tables={tables}"
        )
    if require and any(len(x) > 1 for x in (he, mask, tables)):
        raise SystemExit(f"ambiguous inputs in {raw}: he={he} mask={mask} tables={tables}")
    return (
        he[0] if he else None,
        mask[0] if mask else None,
        tables[0] if tables else None,
    )


def load_cell_table(
    path: str, extra: list[str] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Read the (large) single-cell table; returns (frame, marker names).

    ``extra`` names additional metadata columns to keep (e.g. centroids when
    rendering). Only the requested columns are parsed, which keeps a 1 GB
    table inside a small box's memory.
    """
    header = list(pd.read_csv(path, nrows=0).columns)
    markers = [c for c in header if c not in META_COLUMNS]
    if not markers:
        raise SystemExit(f"no marker columns found in {path}: {header}")
    extra = [c for c in (extra or []) if c in header and c not in markers]
    keep = ["CellID"] + extra + markers
    df = pd.read_csv(path, usecols=keep)
    return df, markers


def positivity_lut(
    df: pd.DataFrame, markers: list[str]
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """(max_id+1, C) uint8 {0,255} cell->positivity lookup, plus thresholds
    and per-marker positive fractions."""
    ids = df["CellID"].to_numpy(dtype=np.int64)
    lut = np.zeros((int(ids.max()) + 1, len(markers)), dtype=np.uint8)
    thresholds: dict[str, float] = {}
    fractions: dict[str, float] = {}
    for c, m in enumerate(markers):
        v = df[m].to_numpy(dtype=np.float32)
        lv = np.log1p(np.clip(v, 0.0, None))
        t = otsu_threshold(lv)
        pos = lv > t
        lut[ids[pos], c] = 255
        thresholds[m] = float(t)
        fractions[m] = float(pos.mean())
    return lut, thresholds, fractions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, help="directory with one patient's files")
    ap.add_argument("--out", required=True, help="patch root (manifest lives here)")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--slide-id", default="")
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--band", type=int, default=1024)
    ap.add_argument("--min-tissue", type=float, default=0.05)
    ap.add_argument("--min-activation", type=int, default=16)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--limit-bands", type=int, default=0, help="smoke-test only")
    args = ap.parse_args()

    slide = args.slide_id or os.path.basename(os.path.normpath(args.raw))
    p = args.patch_size
    he_path, mask_path, table_path = find_inputs(args.raw)

    t0 = time.time()
    he_tif = tifffile.TiffFile(he_path)
    mask_tif = tifffile.TiffFile(mask_path)
    he = he_tif.aszarr(level=0)
    mask = mask_tif.aszarr(level=0)
    import zarr  # imported late: only needed when actually tiling

    he_arr = zarr.open(he)
    mask_arr = zarr.open(mask)
    H, W = mask_arr.shape[:2]
    if tuple(he_arr.shape[:2]) != (H, W):
        raise SystemExit(f"H&E {he_arr.shape} and mask {mask_arr.shape} differ")

    df, markers = load_cell_table(table_path)
    mk_file = os.path.join(args.raw, "markers.csv")
    if os.path.exists(mk_file):
        want = [l.strip() for l in open(mk_file, encoding="utf-8") if l.strip()]
        missing = [m for m in want if m not in markers]
        if missing:
            raise SystemExit(
                f"markers.csv names absent from {os.path.basename(table_path)}: "
                f"{missing}; table columns were {markers}"
            )
        extra = [m for m in markers if m not in set(want)]
        if extra:
            print(f"[{slide}] ignoring non-panel columns: {extra}", flush=True)
        markers = want
    lut, thresholds, fractions = positivity_lut(df, markers)
    n_channels = len(markers)
    print(
        f"[{slide}] {H}x{W}  cells={len(df)}  channels={n_channels}  "
        f"markers={markers}", flush=True
    )
    print(
        f"[{slide}] positive cell fraction: "
        + "  ".join(f"{m}={fractions[m]:.2f}" for m in markers),
        flush=True,
    )

    out_dir = os.path.join(args.out, args.split, slide)
    os.makedirs(out_dir, exist_ok=True)
    stats_dir = os.path.join(args.out, "stats")
    os.makedirs(stats_dir, exist_ok=True)

    rows: list[dict] = []
    n_seen = n_blank = n_empty = 0
    bands = range(0, H, args.band)
    if args.limit_bands:
        bands = range(0, min(H, args.band * args.limit_bands), args.band)

    for y0 in bands:
        y1 = min(H, y0 + args.band)
        m_band = np.asarray(mask_arr[y0:y1])
        he_band = np.asarray(he_arr[y0:y1])
        bh = y1 - y0

        for y in range(0, bh, args.stride):
            for x in range(0, W - p + 1, args.stride):
                if y + p > bh or x + p > W:
                    continue
                n_seen += 1
                he_p = he_band[y : y + p, x : x + p]
                lab_p = m_band[y : y + p, x : x + p]
                if tissue_fraction(he_p) < args.min_tissue:
                    n_blank += 1
                    continue
                if lab_p.size and lab_p.max() >= len(lut):
                    # mask labels beyond the table (rare, filtered objects)
                    pad = np.zeros(
                        (int(lab_p.max()) + 1 - len(lut), n_channels), dtype=np.uint8
                    )
                    lut = np.vstack([lut, pad])
                tgt = lut[np.clip(lab_p, 0, len(lut) - 1)]  # (p, p, C) uint8
                if int((tgt > 0).sum()) < args.min_activation:
                    n_empty += 1
                    continue

                gy, gx = y0 + y, x
                stem = f"{slide}_{gy:05d}_{gx:05d}"
                he_out = os.path.join(out_dir, f"{stem}_he.jpg")
                mif_out = os.path.join(out_dir, f"{stem}_mif.npz")
                Image.fromarray(he_p).save(he_out, quality=args.jpeg_quality)
                np.savez_compressed(
                    mif_out, arr=np.ascontiguousarray(tgt.transpose(2, 0, 1))
                )
                rows.append(
                    {
                        "he_path": he_out,
                        "mif_path": mif_out,
                        "split": args.split,
                        "slide_id": slide,
                        "source": "orion-crc/mask+table",
                    }
                )

        done = min(y1, H)
        rate = done / max(1e-9, time.time() - t0)
        print(
            f"[{slide}] {done}/{H} rows  kept={len(rows)}  blank={n_blank}  "
            f"empty={n_empty}  {rate/1e3:.1f} kpx-row/s",
            flush=True,
        )

    manifest = os.path.join(args.out, "manifest.csv")
    write_header = not os.path.exists(manifest)
    with open(manifest, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if write_header and rows:
            w.writeheader()
        if rows:
            w.writerows(rows)

    stats = {
        "slide_id": slide,
        "shape": [int(H), int(W)],
        "patch_size": p,
        "stride": args.stride,
        "cells": int(len(df)),
        "markers": markers,
        "otsu_threshold_log1p": thresholds,
        "seen": n_seen,
        "blank": n_blank,
        "empty": n_empty,
        "kept": len(rows),
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(stats_dir, f"{slide}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[{slide}] done: {len(rows)} patches -> {manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
