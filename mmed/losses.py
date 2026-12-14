"""Losses.

The reference objective is ``Dice + 0.5 * BCE`` averaged over the 21 channels.
Two things make that subtly wrong for a 21-channel *sparse* target, and both are
configurable here:

1. Channels with zero positives in a patch contribute a degenerate Dice
   (``2*0/(0+0)`` -> the smooth term dominates and the gradient is near zero).
   ``ignore_empty_channels`` masks them out and renormalizes.
2. BCE over all 21 channels is dominated by the ~90% empty pixels. A patch can
   reach a low BCE by predicting nothing everywhere, which is exactly the
   failure mode the density metrics are meant to catch. ``pos_weight`` and
   ``dice_weight`` let you rebalance without changing the architecture.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(
        self,
        smooth: float = 1.0,
        ignore_empty: bool = True,
        from_logits: bool = True,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.ignore_empty = ignore_empty
        self.from_logits = from_logits

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits) if self.from_logits else logits
        dims = (0, 2, 3)
        inter = (probs * target).sum(dim=dims)
        denom = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        loss_per_channel = 1.0 - dice
        if self.ignore_empty:
            present = target.sum(dim=dims) > 0
            if present.any():
                return loss_per_channel[present].mean()
            # No channel has a positive: nothing to learn from Dice.
            return logits.sum() * 0.0
        return loss_per_channel.mean()


class BCELoss(nn.Module):
    def __init__(self, pos_weight: float = 1.0, from_logits: bool = True) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.from_logits = from_logits

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = (
            torch.as_tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
            if self.pos_weight != 1.0
            else None
        )
        return F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=pw, reduction="mean"
        )


class DiceBCELoss(nn.Module):
    """``dice_weight * Dice + bce_weight * BCE``."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.dice = DiceLoss(cfg.smooth, cfg.ignore_empty_channels)
        self.bce = BCELoss(cfg.pos_weight)
        self.dice_weight = cfg.dice_weight
        self.bce_weight = cfg.bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.dice_weight * self.dice(logits, target)
            + self.bce_weight * self.bce(logits, target)
        )


class SoftDensityLoss(nn.Module):
    """Density-matching term.

    Dice rewards overlap; the downstream analysis only reads the *density* of
    each channel. When a channel's activations are scattered single cells,
    overlap-based losses underweight the thing that is actually consumed.
    This term matches mean activation directly and is cheap to add.

    Off by default; enable with ``--override loss.density_weight=0.1``.
    """

    def __init__(self, weight: float = 0.1) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits).mean(dim=(0, 2, 3))
        t = target.mean(dim=(0, 2, 3))
        return F.l1_loss(p, t)


class CombinedLoss(nn.Module):
    def __init__(self, cfg: Any, density_weight: float = 0.0) -> None:
        super().__init__()
        self.main = DiceBCELoss(cfg)
        self.density = SoftDensityLoss() if density_weight > 0 else None
        self.density_weight = density_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.main(logits, target)
        if self.density is not None:
            loss = loss + self.density_weight * self.density(logits, target)
        return loss

    def components(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> dict[str, float]:
        with torch.no_grad():
            d = self.main.dice(logits, target).item()
            b = self.main.bce(logits, target).item()
            out = {"loss_dice": d, "loss_bce": b}
            if self.density is not None:
                out["loss_density"] = self.density(logits, target).item()
            return out


def build_loss(cfg: Any, density_weight: float = 0.0) -> CombinedLoss:
    return CombinedLoss(cfg.loss, density_weight)
