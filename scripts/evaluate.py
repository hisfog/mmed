#!/usr/bin/env python
"""Evaluate a checkpoint on the held-out split and write a per-channel report.

    python scripts/evaluate.py --config configs.vit_pathology_21ch \
        --checkpoint runs/vit_pathology_21ch/best.pt \
        --split test --out runs/vit_pathology_21ch/report.json

The report is JSON with per-channel arrays in the reference paper's channel
order, so two runs can be diffed or plotted side by side without a join.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from mmed import MIF_CHANNELS
from mmed.config import add_config_args, apply_overrides, load_config
from mmed.data import PairedPatchDataset
from mmed.engine import evaluate
from mmed.models import build_model
from mmed.utils import get_logger, load_checkpoint

logger = get_logger()


def format_table(report: dict, channels: list[str]) -> str:
    rows = [
        ("channel", "dice", "pearson8", "dens_mae", "dens_spear", "bias")
    ]
    for ch in channels:
        rows.append(
            (
                ch,
                f"{report['dice_per_channel'].get(ch, float('nan')):.4f}",
                f"{report['pearson_per_channel'].get(ch, float('nan')):.4f}",
                f"{report['density_mae_per_channel'].get(ch, float('nan')):.5f}",
                f"{report['density_spearman_per_channel'].get(ch, float('nan')):.4f}",
                f"{report['density_bias_per_channel'].get(ch, float('nan')):+.5f}",
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for i, r in enumerate(rows):
        out.append("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        if i == 0:
            out.append("  ".join("-" * w for w in widths))
    out.append("")
    out.append(
        f"mean dice {report['dice_mean']:.4f}  "
        f"nuclear {report.get('dice_mean_nuclear', float('nan')):.4f}  "
        f"cytoplasmic {report.get('dice_mean_cytoplasmic', float('nan')):.4f}"
    )
    out.append(f"score {report['score']:.4f}")
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--no-cell-f1", action="store_true")
    args = p.parse_args()

    cfg = apply_overrides(load_config(args.config), args.override)
    if args.batch_size:
        cfg.data.eval_batch_size = args.batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    state = load_checkpoint(args.checkpoint, model, map_location=device)
    logger.info("loaded %s (epoch %s)", args.checkpoint, state.get("epoch"))

    ds = PairedPatchDataset(cfg.data.manifest, args.split, cfg.data, augment=False)
    from torch.utils.data import DataLoader

    loader = DataLoader(
        ds,
        batch_size=cfg.data.eval_batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and torch.cuda.is_available(),
    )
    logger.info("%s: %d patches", args.split, len(ds))

    # Respect the channel count the data actually has (the demo set has 4).
    n_ch = ds[0][1].shape[0]
    if len(cfg.data.channel_names) == n_ch:
        channels = list(cfg.data.channel_names)
    elif n_ch <= len(MIF_CHANNELS):
        channels = list(MIF_CHANNELS[:n_ch])
    else:
        channels = [f"ch{i}" for i in range(n_ch)]

    report = evaluate(
        model, loader, cfg, device,
        compute_cell=not args.no_cell_f1,
        channel_names=channels,
    )
    report["split"] = args.split
    report["checkpoint"] = os.path.abspath(args.checkpoint)
    report["n_patches"] = len(ds)

    print(format_table(report, channels))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
