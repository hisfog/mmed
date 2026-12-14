"""Pluggable target representations for the H&E -> virtual-mIF task.

    mosaic(n)     tile the n channels into a grid montage -> a single image
                  (the "宫格图" / contact-sheet view; lets RGB backbones be reused)
    channels(n)   keep pixel-aligned (n, H, W) — preserves cross-marker co-location

Both builders are shape-agnostic over the batch dim and are inverses of each
other up to the padding slot (mosaic of 19 uses a 4x5 grid = 20 slots).
"""

from __future__ import annotations

import math

import torch


def grid(n: int) -> tuple[int, int]:
    """Smallest (rows, cols) grid that holds n cells, near-square."""
    cols = max(1, math.ceil(math.sqrt(n)))
    rows = max(1, math.ceil(n / cols))
    return rows, cols


def to_mosaic(tgt: torch.Tensor) -> torch.Tensor:
    """(..., C, H, W) -> (..., 1, rows*H, cols*W)."""
    *lead, C, H, W = tgt.shape
    rows, cols = grid(C)
    canvas = tgt.new_zeros((*lead, 1, rows * H, cols * W))
    for c in range(C):
        r, col = divmod(c, cols)
        canvas[..., 0, r * H:(r + 1) * H, col * W:(col + 1) * W] = tgt[..., c, :, :]
    return canvas


def from_mosaic(mosaic: torch.Tensor, n: int) -> torch.Tensor:
    """(..., 1, rows*H, cols*W) -> (..., n, H, W)."""
    *lead, _, H, W = mosaic.shape
    rows, cols = grid(n)
    h, w = H // rows, W // cols
    out = []
    for c in range(n):
        r, col = divmod(c, cols)
        out.append(mosaic[..., 0, r * h:(r + 1) * h, col * w:(col + 1) * w])
    return torch.stack(out, dim=-3)


def build(target, representation: str):
    """Convert a (C,H,W) [0,1] target to the requested representation (batch-able)."""
    if representation == "mosaic":
        return to_mosaic(target)
    if representation == "channels":
        return target
    raise ValueError(f"unknown representation {representation!r} (mosaic|channels)")


def repeat_to_grid(x: torch.Tensor, n: int) -> torch.Tensor:
    """Tile a full image (e.g. H&E) into each of the n mosaic cells.

    (..., C, H, W) -> (..., C, rows*H, cols*W), same x repeated in every cell.
    Used to condition a mosaic-generation model with the same H&E in each tile.
    """
    *lead, C, H, W = x.shape
    rows, cols = grid(n)
    canvas = x.new_zeros((*lead, C, rows * H, cols * W))
    for r in range(rows):
        for col in range(cols):
            canvas[..., :, r * H:(r + 1) * H, col * W:(col + 1) * W] = x
    return canvas


def to_rgb_mosaic(tgt: torch.Tensor) -> torch.Tensor:
    """Lossless RGB montage: pack 3 markers into R/G/B of each grid cell.

    (..., C, H, W) -> (..., 3, rows*H, cols*W) where cell c//3 holds markers
    3i,3i+1,3i+2 in its R,G,B channels. Exact inverse in :func:`from_rgb_mosaic`.
    """
    *lead, C, H, W = tgt.shape
    cells = max(1, math.ceil(C / 3))
    rows, cols = grid(cells)
    canvas = tgt.new_zeros((*lead, 3, rows * H, cols * W))
    for c in range(C):
        cell, ch = divmod(c, 3)
        r, col = divmod(cell, cols)
        canvas[..., ch, r * H:(r + 1) * H, col * W:(col + 1) * W] = tgt[..., c, :, :]
    return canvas


def from_rgb_mosaic(mosaic: torch.Tensor, n: int) -> torch.Tensor:
    """(..., 3, rows*H, cols*W) -> (..., n, H, W). Exact inverse of to_rgb_mosaic."""
    *lead, _, H, W = mosaic.shape
    cells = max(1, math.ceil(n / 3))
    rows, cols = grid(cells)
    h, w = H // rows, W // cols
    out = []
    for c in range(n):
        cell, ch = divmod(c, 3)
        r, col = divmod(cell, cols)
        out.append(mosaic[..., ch, r * h:(r + 1) * h, col * w:(col + 1) * w])
    return torch.stack(out, dim=-3)