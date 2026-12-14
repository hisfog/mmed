"""Faithful NestedUNet baseline: the reference method's architecture.

Use this to reproduce the published numbers before claiming an improvement.
The only deviations from the reference are the shared training harness and the
extra density metrics; the network, loss, and binarization match.
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

CONFIG = Config(
    name="nested_unet_21ch",
    seed=0,
    output_dir="runs/nested_unet_21ch",
    data=DataConfig(
        manifest=os.environ.get("MMED_MANIFEST", "data/manifest.csv"),
        patch_size=256,
        num_channels=21,
        binarize="otsu",
        otsu_per_channel=True,
        num_workers=12,
        batch_size=16,
        eval_batch_size=32,
        augment=True,
    ),
    model=ModelConfig(
        arch="nested_unet",
        num_channels=21,
        unet_base_channels=32,  # ~9.16M params at 21 outputs
    ),
    loss=LossConfig(dice_weight=1.0, bce_weight=0.5, ignore_empty_channels=True),
    train=TrainConfig(
        epochs=250,  # the reference trains for 250 epochs
        lr=1e-4,
        weight_decay=1e-4,
        amp="bf16",
        ema=False,
    ),
    eval=EvalConfig(threshold=0.5, window=8, compute_cell_f1=True),
)
