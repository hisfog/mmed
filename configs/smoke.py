"""Smoke config: tiny model, synthetic data, CPU-runnable end to end.

Used by the test suite and by ``scripts/make_demo_data.py``. It is deliberately
small enough to finish in under a minute so that a broken data path or a shape
mismatch surfaces immediately rather than 40 minutes into a real run.
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

_HERE = os.environ.get("MMED_DEMO_DIR", "data/demo")

CONFIG = Config(
    name="smoke",
    seed=0,
    output_dir=os.path.join(_HERE, "runs", "smoke"),
    data=DataConfig(
        manifest=os.path.join(_HERE, "manifest.csv"),
        patch_size=64,
        num_channels=4,
        binarize="none",
        min_tissue_frac=0.0,
        min_total_activation=0,
        num_workers=0,
        batch_size=4,
        eval_batch_size=4,
        augment=True,
        persistent_workers=False,
    ),
    model=ModelConfig(
        arch="vit_dpt",
        encoder="scratch",
        encoder_size=64,
        encoder_patch_size=16,
        embed_dim=96,
        encoder_depth=2,
        tap_fractions=(0.5, 1.0),
        freeze_encoder=False,
        decoder_dim=32,
        use_hr_stem=True,
        hr_stem_channels=(8, 16, 32),
        num_channels=4,
    ),
    loss=LossConfig(dice_weight=1.0, bce_weight=0.5, ignore_empty_channels=True),
    train=TrainConfig(
        epochs=2,
        lr=1e-3,
        amp="off",
        log_every=1,
        eval_every_epochs=1,
        save_every_epochs=1,
    ),
    eval=EvalConfig(threshold=0.5, window=4, compute_cell_f1=False),
)
