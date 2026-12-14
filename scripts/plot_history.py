#!/usr/bin/env python
"""Plot a run's history.json (loss + validation metrics) to a PNG.

    python scripts/plot_history.py --run runs/orion_nested_unet_19ch \
        --out /data/jupyter/orion_vis/orion_nested_unet_loss.png
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_steps(log_path: str) -> list[tuple[float, float]]:
    """(global_step, running_loss) pairs from the trainer's step log lines."""
    import re

    pat = re.compile(r"epoch (\d+)\s+step (\d+)/(\d+)\s+loss ([0-9.]+)")
    per_epoch: dict[int, int] = {}
    out: list[tuple[float, float]] = []
    for line in open(log_path, errors="ignore"):
        m = pat.search(line)
        if not m:
            continue
        ep, step, total, loss = int(m[1]), int(m[2]), int(m[3]), float(m[4])
        base = per_epoch.setdefault(ep, 0)
        out.append((base + step, loss))
        if step + 1 >= total:
            per_epoch[ep] = base + total
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="directory holding history.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--log", default="", help="train.log to plot per-step loss from")
    args = ap.parse_args()

    path = (
        args.run
        if args.run.endswith(".json")
        else os.path.join(args.run, "history.json")
    )
    log_path = args.log or (
        os.path.join(args.run, "train.log") if os.path.isdir(args.run) else ""
    )
    hist = json.load(open(path))
    if not hist:
        raise SystemExit(f"{path} is empty")
    ep = [h["epoch"] for h in hist]

    series = {}
    for key in ("loss", "val_dice_mean", "val_window_pearson_mean",
                "val_density_spearman_mean", "val_score"):
        vals = [h.get(key) for h in hist]
        if any(v is not None for v in vals):
            series[key] = vals

    steps = parse_steps(log_path) if log_path and os.path.exists(log_path) else []
    n = len(series) + (1 if steps else 0)
    n = max(n, 1)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4), squeeze=False)
    k = 0
    if steps:
        ax = axes[0][0]
        ax.plot([s for s, _ in steps], [v for _, v in steps], lw=1.2)
        ax.set_title("train loss (per log step)", fontsize=10)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        k = 1
    for key, vals in series.items():
        ax = axes[0][k]
        pts = [(e, v) for e, v in zip(ep, vals) if v is not None]
        k += 1
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.4)
        ax.set_title(key, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(args.title or os.path.basename(os.path.normpath(args.run)), fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
