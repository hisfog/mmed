"""Whole-slide inference: tiled, overlapped, blended.

The reference pipeline tiles at 256 px with stride 128 and stitches the
per-channel predictions back into a slide-level virtual mIF. Two details that
matter for anything you do downstream:

* Overlap is not cosmetic. Hard tile boundaries create straight lines of
  activation that will show up as spurious structure in density and entropy
  metrics. We blend with a Hann window so seams are not measurable.
* Densities must be computed on the *stitched* map, not averaged over tiles.
  Tile-level means weight each tile equally; tissue-occupancy varies per tile
  and the two differ on a slide with large blank regions.

This module is intentionally free of openslide. It reads any image PIL can
open, plus optional .npy. For real WSIs, use :func:`read_wsi_openslide`.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def hann_window(size: int) -> np.ndarray:
    """2-D Hann window, strictly positive so no pixel has zero weight."""
    w = np.hanning(size + 2)[1:-1].astype(np.float32)
    win = np.outer(w, w)
    return win / win.max()


@torch.no_grad()
def predict_tiles(
    model: nn.Module,
    tiles: torch.Tensor,
    device: torch.device,
    amp: str = "bf16",
    batch_size: int = 12,
) -> torch.Tensor:
    """Run the model over a (N, 3, H, W) tile stack; return (N, C, H, W) probs."""
    model.eval()
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    use_amp = amp in ("bf16", "fp16") and device.type == "cuda"
    outs = []
    for i in range(0, tiles.shape[0], batch_size):
        chunk = tiles[i : i + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            logits = model(chunk)
        outs.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(outs, dim=0)


def tile_image(
    image: np.ndarray, patch: int, stride: int, pad_value: int = 255
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Cut an (H, W, 3) image into tiles; pad the right/bottom edge.

    Returns (coordinates, padded_image). Coordinates are the top-left corner of
    each tile in padded-image space.
    """
    h, w = image.shape[:2]
    n_h = max(1, int(np.ceil((h - patch) / stride)) + 1) if h > patch else 1
    n_w = max(1, int(np.ceil((w - patch) / stride)) + 1) if w > patch else 1
    padded_h = max(h, (n_h - 1) * stride + patch)
    padded_w = max(w, (n_w - 1) * stride + patch)
    if padded_h != h or padded_w != w:
        padded = np.full((padded_h, padded_w, 3), pad_value, dtype=image.dtype)
        padded[:h, :w] = image
    else:
        padded = image
    coords = [
        (y * stride, x * stride)
        for y in range(n_h)
        for x in range(n_w)
    ]
    return coords, padded


def stitch(
    preds: np.ndarray,
    coords: list[tuple[int, int]],
    shape: tuple[int, int],
    patch: int,
) -> np.ndarray:
    """Hann-blend (N, C, p, p) tile predictions into (C, H, W) maps."""
    c = preds.shape[1]
    h, w = shape
    acc = np.zeros((c, h, w), dtype=np.float32)
    weight = np.zeros((1, h, w), dtype=np.float32)
    win = hann_window(patch)
    for i, (y, x) in enumerate(coords):
        y2, x2 = min(y + patch, h), min(x + patch, w)
        ph, pw = y2 - y, x2 - x
        w_ = win[:ph, :pw]
        acc[:, y:y2, x:x2] += preds[i, :, :ph, :pw] * w_
        weight[:, y:y2, x:x2] += w_
    return acc / np.maximum(weight, 1e-6)


def normalize_he(tile: np.ndarray, mean: tuple, std: tuple) -> np.ndarray:
    x = tile.astype(np.float32) / 255.0
    x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return np.transpose(x, (2, 0, 1))


@torch.no_grad()
def infer_slide(
    model: nn.Module,
    image: np.ndarray,
    cfg: Any,
    device: torch.device,
    level_downsample: int = 1,
) -> dict[str, Any]:
    """Full-slide inference from an in-memory RGB array.

    Returns per-channel probability maps and the activation densities computed
    on the stitched output -- the two things the downstream analysis needs.
    """
    patch = cfg.data.patch_size
    stride = max(1, patch // 2)
    mean, std = cfg.data.mean, cfg.data.std

    coords, padded = tile_image(image, patch, stride)
    tiles = np.stack(
        [normalize_he(padded[y : y + patch, x : x + patch], mean, std) for y, x in coords]
    )
    probs = predict_tiles(
        model,
        torch.from_numpy(tiles),
        device,
        amp=cfg.train.amp,
        batch_size=max(1, cfg.data.eval_batch_size),
    )
    maps = stitch(
        probs.numpy(), coords, padded.shape[:2], patch
    )

    threshold = cfg.eval.threshold
    density = (maps > threshold).mean(axis=(1, 2))
    return {
        "maps": maps,  # (C, H, W) float32 probabilities
        "density": density,  # (C,) activation density
        "threshold": threshold,
        "downsample": level_downsample,
        "n_tiles": len(coords),
    }


def save_slide_output(
    out: dict[str, Any],
    out_dir: str,
    stem: str,
    channels: list[str],
    save_maps: bool = True,
    dtype: str = "float16",
) -> None:
    """Persist maps (optionally) and per-channel densities as .npy/.csv."""
    import json

    os.makedirs(out_dir, exist_ok=True)
    if save_maps:
        maps = out["maps"].astype(np.float16 if dtype == "float16" else np.float32)
        np.save(os.path.join(out_dir, f"{stem}_mif.npy"), maps)
    with open(os.path.join(out_dir, f"{stem}_density.json"), "w") as f:
        json.dump(
            {
                "channels": channels,
                "density": [float(v) for v in out["density"]],
                "threshold": out["threshold"],
            },
            f,
            indent=2,
        )


def read_wsi_openslide(path: str, level: int | None = None) -> tuple[np.ndarray, int]:
    """Read a WSI thumbnail/full level via openslide if available.

    Returns (rgb, downsample_factor). Requires the optional ``wsi`` extra.
    """
    try:
        import openslide
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "openslide is required for .svs/.ndpi input: pip install 'mmed[wsi]'"
        ) from e
    slide = openslide.OpenSlide(path)
    lvl = level if level is not None else slide.level_count - 1
    dims = slide.level_dimensions[lvl]
    img = slide.read_region((0, 0), lvl, dims).convert("RGB")
    ds = int(slide.level_downsamples[lvl])
    return np.array(img), ds
