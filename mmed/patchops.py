"""Numpy-only patch helpers shared by the data loader and preprocessing.

Kept free of torch so whole-slide preprocessing (``scripts/orion_prepare.py``)
can run on machines without a GPU stack installed.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Otsu thresholding (numpy only -- no skimage/cv2 dependency)
# --------------------------------------------------------------------------- #


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's method on a 1-D array of intensities in [0, 1]."""
    v = values.ravel()
    if v.size == 0:
        return 0.5
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.5
    vmin, vmax = float(v.min()), float(v.max())
    if vmax - vmin < 1e-8:
        return float(vmax)
    hist, edges = np.histogram(v, bins=bins, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    p = hist / hist.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 1e-12, (mu_t * omega - mu) ** 2 / denom, 0.0)
    # Between-class variance is flat across a clean bimodal gap, so argmax would
    # return the *first* bin of the plateau -- i.e. right at the edge of the low
    # mode, where any noise flips labels. Take the middle of the plateau.
    best = sigma_b.max()
    plateau = np.flatnonzero(sigma_b >= best - 1e-12)
    k = int(plateau[len(plateau) // 2]) if plateau.size else int(np.argmax(sigma_b))
    return float(centers[k])


def binarize_mif(mif: np.ndarray, per_channel: bool = True) -> np.ndarray:
    """Otsu-binarize continuous mIF to {0, 1}.

    ``mif`` is (C, H, W) in [0, 1]; returns the same shape as float32.
    Per-channel thresholds are the reference behaviour: each protein has its own
    background level, so a single global threshold across 21 channels biases the
    sparse ones almost entirely to zero.
    """
    if mif.ndim != 3:
        raise ValueError(f"mIF must be (C, H, W), got {mif.shape}")
    out = np.zeros_like(mif, dtype=np.float32)
    if per_channel:
        for c in range(mif.shape[0]):
            t = otsu_threshold(mif[c])
            out[c] = (mif[c] > t).astype(np.float32)
    else:
        t = otsu_threshold(mif)
        out[:] = (mif > t).astype(np.float32)
    return out


# --------------------------------------------------------------------------- #
# Tissue / blank detection
# --------------------------------------------------------------------------- #


def tissue_fraction(he: np.ndarray) -> float:
    """Fraction of pixels that look like stained tissue rather than glass.

    H&E background is near-white and low saturation; tissue has either stain
    saturation or darkness. Cheap and dependency-free.
    """
    x = he.astype(np.float32) / 255.0
    mx = x.max(axis=-1)
    mn = x.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    dark = 1.0 - mx
    tissue = (sat > 0.12) | (dark > 0.25)
    return float(tissue.mean())
