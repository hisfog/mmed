#!/usr/bin/env python
"""Whole-slide inference: H&E slide -> per-channel virtual mIF + densities.

    python scripts/infer_slide.py --config configs.vit_pathology_21ch \
        --checkpoint runs/.../best.pt --slide /path/slide.png --out runs/infer

Accepts .svs/.ndpi/.tiff via openslide when installed, otherwise any image PIL
can open. Output per slide:

    <stem>_mif.npy      (C, H, W) float16 probabilities
    <stem>_density.json per-channel activation density + threshold

Densities are computed on the stitched map, not averaged over tiles.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image

from mmed import MIF_CHANNELS
from mmed.config import add_config_args, apply_overrides, load_config
from mmed.inference import infer_slide, read_wsi_openslide, save_slide_output
from mmed.models import build_model
from mmed.utils import get_logger, load_checkpoint

logger = get_logger()

WSI_SUFFIXES = (".svs", ".ndpi", ".scn", ".mrxs", ".vms", ".vmu", ".tif", ".tiff")


def load_slide(path: str) -> np.ndarray:
    if path.lower().endswith(WSI_SUFFIXES) and not path.lower().endswith(".png"):
        try:
            rgb, ds = read_wsi_openslide(path)
            logger.info("openslide: read at downsample %dx", ds)
            return rgb
        except ImportError:
            logger.warning("openslide unavailable, falling back to PIL")
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--slide", required=True, nargs="+")
    p.add_argument("--out", default="runs/infer")
    p.add_argument("--save-maps", action="store_true")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = p.parse_args()

    cfg = apply_overrides(load_config(args.config), args.override)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    # Channel names follow the model's output count, so a 4-channel demo model
    # produces a 4-entry density file instead of a truncated 21-entry one.
    n_ch = cfg.model.num_channels
    if len(cfg.data.channel_names) == n_ch:
        channels = list(cfg.data.channel_names)
    elif n_ch <= len(MIF_CHANNELS):
        channels = list(MIF_CHANNELS[:n_ch])
    else:
        channels = [f"ch{i}" for i in range(n_ch)]

    for slide_path in args.slide:
        logger.info("processing %s", slide_path)
        image = load_slide(slide_path)
        logger.info("  image %s", image.shape)
        out = infer_slide(model, image, cfg, device)
        stem = os.path.splitext(os.path.basename(slide_path))[0]
        save_slide_output(
            out, args.out, stem, channels,
            save_maps=args.save_maps, dtype=args.dtype,
        )
        top = np.argsort(-out["density"])[:5]
        logger.info(
            "  %d tiles, top channels: %s",
            out["n_tiles"],
            ", ".join(f"{channels[i]}={out['density'][i]:.4f}" for i in top),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
