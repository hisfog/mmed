#!/usr/bin/env python
"""Run the backbone ablation matrix described in the README.

Every arm shares the data, loss, schedule, and metrics; only ``model.encoder``
changes. That is the whole point -- if two runs differ in anything else, the
number they produce does not answer the question.

    python scripts/run_ablation.py --config configs.vit_pathology_21ch \
        --arms base scratch dinov2 uni2 --epochs 40

    python scripts/run_ablation.py --config configs.vit_pathology_21ch \
        --arms all --dry-run            # print the commands, run nothing

The output is one row per arm with the metrics that matter, plus the GPU-hours
each cost. A backbone that wins Dice but needs 10x the compute is not a win;
having both columns makes that visible instead of arguable.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# name -> (encoder spec, human note)
ARMS: dict[str, tuple[str, str]] = {
    "base": ("none", "NestedUNet-adjacent: decoder + conv stem, no ViT"),
    "scratch": ("scratch", "same ViT architecture, no pretraining (capacity control)"),
    "dinov2": ("hf:facebook/dinov2-large", "natural-image ViT (domain-gap control)"),
    "uni": ("hf:MahmoodLab/UNI", "pathology ViT-L/16"),
    "uni2": ("hf:MahmoodLab/UNI2-h", "pathology ViT-g, 1536-d"),
    "gigapath": ("hf:prov-gigapath/prov-gigapath", "pathology ViT-g/14"),
    "virchow2": ("hf:paige-ai/Virchow2", "pathology ViT-H/14"),
    "uni2_lora": ("hf:MahmoodLab/UNI2-h", "UNI2-h + LoRA rank 8 (adaptation control)"),
}


def build_command(args, arm: str) -> list[str]:
    encoder, _ = ARMS[arm]
    out = os.path.join(args.out_root, arm)
    cmd = [
        sys.executable, "scripts/train.py",
        "--config", args.config,
        f"--override=model.encoder={encoder}",
        f"--override=train.epochs={args.epochs}",
        f"--override=output_dir={out}",
    ]
    if arm == "uni2_lora":
        cmd += ["--override=model.lora_rank=8", "--override=model.freeze_encoder=True"]
    if arm == "base":
        # `none` still needs the HR stem, which is on by default.
        cmd += ["--override=model.tap_fractions=1.0"]
    return cmd


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs.vit_pathology_21ch")
    p.add_argument("--arms", nargs="+", default=["base", "scratch", "dinov2", "uni2"])
    p.add_argument("--epochs", type=int, default=0, help="0 keeps the config value")
    p.add_argument("--out-root", default="runs/ablation")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.arms == ["all"]:
        args.arms = list(ARMS)

    unknown = [a for a in args.arms if a not in ARMS]
    if unknown:
        p.error(f"unknown arms {unknown}; choose from {list(ARMS)}")

    os.makedirs(args.out_root, exist_ok=True)
    rows = []
    for arm in args.arms:
        cmd = build_command(args, arm)
        note = ARMS[arm][1]
        print(f"\n=== {arm}: {note}")
        print("    " + " ".join(cmd))
        if args.dry_run:
            continue

        t0 = time.time()
        rc = subprocess.call(cmd)
        elapsed = time.time() - t0
        if rc != 0:
            print(f"    FAILED (exit {rc}) after {elapsed / 60:.1f} min")
            rows.append({"arm": arm, "status": f"exit_{rc}", "minutes": elapsed / 60})
            continue

        report_path = os.path.join(args.out_root, arm, "test_metrics.json")
        row: dict = {"arm": arm, "status": "ok", "minutes": elapsed / 60}
        if os.path.exists(report_path):
            with open(report_path) as f:
                r = json.load(f)
            for k in (
                "dice_mean", "dice_mean_nuclear", "dice_mean_surface",
                "dice_mean_cytoplasmic", "pearson_mean",
                "density_spearman_mean", "density_mae_mean", "cell_f1", "score",
            ):
                if k in r and r[k] == r[k]:  # skip NaN
                    row[k] = round(float(r[k]), 4)
        rows.append(row)

    if args.dry_run:
        return 0

    summary_path = os.path.join(args.out_root, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {summary_path}")

    cols = ["arm", "dice_mean", "dice_mean_nuclear", "dice_mean_cytoplasmic",
            "density_spearman_mean", "density_mae_mean", "minutes"]
    present = [c for c in cols if any(c in r for r in rows)]
    if present:
        widths = [
            max([len(c)] + [len(str(r.get(c, ""))) for r in rows]) for c in present
        ]
        print("  ".join(c.ljust(w) for c, w in zip(present, widths)))
        print("  ".join("-" * w for w in widths))
        for r in rows:
            print("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(present, widths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
