"""Metric implementations.

All metrics take boolean/float tensors of shape (B, C, H, W) and return a dict
of scalars. They are written to match the reference paper's three levels of
granularity, plus two additions argued for in the design note:

    dice            pixel level, per channel, skipping blank regions
    window_pearson  cell level: 8x8 window activation counts, then Pearson
    density_spearman slide level: per-patch activation density, then Spearman
    density_mae     direct error on the quantity the downstream analysis uses
    cell_f1         connected-component F1, catches "right density, wrong place"

The last two are the ones that matter if you intend to use the output for
clinical association analysis rather than for pictures.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _to_numpy_bool(x: Any, threshold: float = 0.5) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x) > threshold


def _window_sum(mask: np.ndarray, window: int) -> np.ndarray:
    """Sum per window over the last two dims. (..., H, W) -> (..., H//w, W//w)."""
    h = mask.shape[-2] // window * window
    w = mask.shape[-1] // window * window
    if h == 0 or w == 0:
        return np.zeros(mask.shape[:-2] + (0, 0), dtype=np.float32)
    m = mask[..., :h, :w].astype(np.float32)
    shape = m.shape[:-2] + (h // window, window, w // window, window)
    return m.reshape(shape).sum(axis=(-3, -1))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r with a documented convention for constant inputs.

    Correlation is mathematically undefined when either side has zero variance.
    That case is *common* here: a sparse channel in a small batch can have two
    active windows with identical counts. Returning NaN would silently drop
    those batches from the per-channel mean and make ablation comparisons jump
    around, so we define it explicitly:

        both constant and equal      -> 1.0  (perfect agreement)
        both constant, different     -> 0.0  (no linear relation)

    This cannot inflate a score in practice: a constant prediction is already
    caught by the density metrics, which are computed on the same tensors.
    """
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.size < 2:
        return float("nan")
    da = a - a.mean()
    db = b - b.mean()
    va = float((da * da).sum())
    vb = float((db * db).sum())
    if va < 1e-12 or vb < 1e-12:
        if va < 1e-12 and vb < 1e-12:
            return 1.0 if abs(float(a[0]) - float(b[0])) < 1e-9 else 0.0
        return 0.0
    return float((da * db).sum() / np.sqrt(va * vb))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 3:
        return float("nan")
    ra = _rankdata(a)
    rb = _rankdata(b)
    return _pearson(ra, rb)


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties handled (scipy-free)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    # Collapse ties to their mean rank.
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            mean_rank = ranks[order[i : j + 1]].mean()
            ranks[order[i : j + 1]] = mean_rank
        i = j + 1
    return ranks


# --------------------------------------------------------------------------- #
# Pixel-level
# --------------------------------------------------------------------------- #


def dice_per_channel(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> np.ndarray:
    """Dice per channel, averaged over the batch. NaN where GT is empty."""
    p = (pred > threshold).float()
    t = (target > 0.5).float()
    dims = (0, 2, 3)
    inter = (p * t).sum(dim=dims)
    denom = p.sum(dim=dims) + t.sum(dim=dims)
    dice = (2 * inter + smooth) / (denom + smooth)
    # A channel with no positives anywhere in the batch has a meaningless Dice.
    empty = t.sum(dim=dims) == 0
    return torch.where(empty, torch.full_like(dice, float("nan")), dice).cpu().numpy()


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    p = pred > threshold
    t = target > 0.5
    return (p == t).float().mean().item(), (p | t).sum().item()


# --------------------------------------------------------------------------- #
# Cell level
# --------------------------------------------------------------------------- #


def window_pearson(
    pred: torch.Tensor,
    target: torch.Tensor,
    window: int = 8,
    threshold: float = 0.5,
    skip_blank: bool = True,
) -> np.ndarray:
    """Pearson correlation of windowed activation counts, per channel.

    This is the cell-level metric: it forgives small localization errors and
    rewards getting the *number* of activated cells right in each neighborhood.
    """
    p = _to_numpy_bool(pred, threshold)
    t = _to_numpy_bool(target, 0.5)

    sw_p = _window_sum(p, window)
    sw_t = _window_sum(t, window)
    if sw_p.size == 0:
        return np.full((p.shape[1],), np.nan)

    b, c = sw_p.shape[:2]
    out = np.full((c,), np.nan, dtype=np.float64)
    for ch in range(c):
        a = sw_p[:, ch].ravel()
        bb = sw_t[:, ch].ravel()
        if skip_blank:
            keep = (a + bb) > 0
            a, bb = a[keep], bb[keep]
        out[ch] = _pearson(a, bb)
    return out


def density_mae(
    pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5
) -> np.ndarray:
    """Mean absolute error on per-patch activation density, per channel.

    This is the quantity the downstream protein-biomarker association actually
    consumes, and it is *not* what Dice measures.
    """
    p = (pred > threshold).float().mean(dim=(0, 2, 3))
    t = (target > 0.5).float().mean(dim=(0, 2, 3))
    return (p - t).abs().cpu().numpy()


def density_error(
    pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5
) -> dict:
    """Signed density error statistics per channel (bias matters for pooling)."""
    p = (pred > threshold).float().mean(dim=(0, 2, 3))
    t = (target > 0.5).float().mean(dim=(0, 2, 3))
    diff = (p - t).cpu().numpy()
    nan = np.isnan(diff)
    return {
        "density_bias": np.nanmean(diff, axis=0) if diff.size else diff,
        "density_abs_err": np.nanmean(np.abs(diff), axis=0) if diff.size else diff,
        "empty": nan.all(axis=0) if diff.ndim else nan,
    }


# --------------------------------------------------------------------------- #
# Density -> Spearman across patches (computed by the evaluator, not per batch)
# --------------------------------------------------------------------------- #


def slide_spearman(
    pred_densities: np.ndarray, gt_densities: np.ndarray
) -> np.ndarray:
    """Spearman between predicted and GT density across patches, per channel.

    ``pred_densities`` / ``gt_densities`` are (N, C).
    """
    c = pred_densities.shape[1]
    return np.array(
        [_spearman(pred_densities[:, i], gt_densities[:, i]) for i in range(c)]
    )


# --------------------------------------------------------------------------- #
# Connected-component F1
# --------------------------------------------------------------------------- #


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected labelling via scipy if present, else a BFS fallback."""
    try:
        from scipy import ndimage

        lab, n = ndimage.label(mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        return lab, int(n)
    except Exception:
        return _label_bfs(mask)


def _label_bfs(mask: np.ndarray) -> tuple[np.ndarray, int]:
    from collections import deque

    h, w = mask.shape
    lab = np.zeros((h, w), dtype=np.int32)
    n = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and lab[y, x] == 0:
                n += 1
                q = deque([(y, x)])
                lab[y, x] = n
                while q:
                    cy, cx = q.popleft()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and lab[ny, nx] == 0:
                            lab[ny, nx] = n
                            q.append((ny, nx))
    return lab, n


def cell_f1(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    min_pixels: int = 10,
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    """Greedy IoU-matched cell detection F1, averaged over batch and channels.

    A "cell" here is a connected component above ``min_pixels``. This is a
    proxy for instance-level quality without needing a full segmentation
    model; it catches the failure mode Dice hides, where density is right but
    the objects are smeared into one blob.
    """
    p = _to_numpy_bool(pred, threshold)
    t = _to_numpy_bool(target, 0.5)
    tp = fp = fn = 0
    for b in range(p.shape[0]):
        for c in range(p.shape[1]):
            pl, npred = _label(p[b, c])
            tl, ngt = _label(t[b, c])
            p_sizes = np.bincount(pl.ravel())[1:] if npred else np.array([])
            t_sizes = np.bincount(tl.ravel())[1:] if ngt else np.array([])
            p_keep = {i + 1 for i, s in enumerate(p_sizes) if s >= min_pixels}
            t_keep = {i + 1 for i, s in enumerate(t_sizes) if s >= min_pixels}
            matched = set()
            for pid in p_keep:
                region = pl == pid
                ids, counts = np.unique(tl[region], return_counts=True)
                best, best_iou = None, 0.0
                for tid, inter in zip(ids, counts):
                    if tid == 0 or tid not in t_keep:
                        continue
                    union = region.sum() + (tl == tid).sum() - inter
                    iou = inter / union if union else 0.0
                    if iou > best_iou:
                        best, best_iou = tid, iou
                if best is not None and best_iou >= iou_thresh and best not in matched:
                    matched.add(best)
                    tp += 1
                else:
                    fp += 1
            fn += len(t_keep - matched)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2 * prec * rec / (prec + rec)
        if np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0
        else float("nan")
    )
    return {"cell_precision": prec, "cell_recall": rec, "cell_f1": f1}


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

# Localization groups used for stratified reporting. The reference paper's most
# reproducible finding is that nuclear markers translate far better than
# cytoplasmic/surface ones; averaging all 21 hides that.
#
# Keys are normalized (lowercase, alphanumerics only) so that "CD8a", "CD8" and
# "cd8" all resolve, and so that panels from other datasets (ORION-CRC uses
# "Hoechst", "CD3e", "Pan-CK", ...) work without a second table.
LOCALIZATION = {
    "dapi": "nuclear", "phh3": "nuclear", "ki67": "nuclear", "tbet": "nuclear",
    "hoechst": "nuclear", "foxp3": "nuclear",
    "cd4": "surface", "cd138": "surface", "cd11c": "surface", "cd14": "surface",
    "cd3": "surface", "cd3e": "surface", "cd8": "surface", "cd8a": "surface",
    "cd20": "surface", "cd16": "surface", "cd34": "surface", "cd31": "surface",
    "pd1": "surface", "pdl1": "surface", "cd45": "surface", "cd45ro": "surface",
    "cd163": "surface",
    "cd68": "cytoplasmic", "tryptase": "cytoplasmic", "caspase3": "cytoplasmic",
    "transgelin": "cytoplasmic", "ck": "cytoplasmic", "pancyk": "cytoplasmic",
    "pancytokeratin": "cytoplasmic", "ecadherin": "cytoplasmic",
    "actin": "cytoplasmic", "sma": "cytoplasmic",
}


def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def stratified_mean(values: np.ndarray, channel_names: list[str]) -> dict[str, float]:
    """Mean of a per-channel array, overall and per subcellular localization."""
    out = {"mean": float(np.nanmean(values)) if values.size else float("nan")}
    groups: dict[str, list[float]] = {}
    for i, name in enumerate(channel_names):
        if i >= values.size:
            break
        loc = LOCALIZATION.get(_norm(name), "unknown")
        groups.setdefault(loc, []).append(values[i])
    for loc, vals in groups.items():
        arr = np.array(vals, dtype=np.float64)
        out[f"mean_{loc}"] = float(np.nanmean(arr)) if arr.size else float("nan")
    return out
