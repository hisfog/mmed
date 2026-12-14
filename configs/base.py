"""Base config shared by every experiment.

Subclass-and-override is the intended pattern: configs stay diffable, and an
IDE can jump from a field usage straight to its declaration in mmed/config.py.

Each concrete config module must expose a module-level ``CONFIG`` instance.
"""

from __future__ import annotations

from mmed.config import (
    Config,
    DataConfig,
    EvalConfig,
    LossConfig,
    ModelConfig,
    TrainConfig,
)

CONFIG = Config(
    name="base",
    seed=0,
    output_dir="runs/base",
    data=DataConfig(
        manifest="data/manifest.csv",
        patch_size=256,
        num_channels=21,
        binarize="otsu",
        min_tissue_frac=0.05,
        num_workers=8,
        batch_size=16,
        eval_batch_size=32,
    ),
    model=ModelConfig(
        arch="vit_dpt",
        encoder="none",
        encoder_size=224,
        num_channels=21,
    ),
    loss=LossConfig(),
    train=TrainConfig(),
    eval=EvalConfig(),
)
