"""Orion-CRC, 19-channel targets — rectified-flow generative baseline (pixel-space).

Same data/targets as ``orion_nested_unet_19ch``; only the model differs. The
generative head runs rectified flow (velocity prediction) in **pixel space** over
one of three target representations (`model.flow_representation`):

    channels     (C, H, W) pixel-aligned tensor            (cross-marker kept)
    mosaic       grayscale grid montage, 1 marker per cell (visual / RGB reuse)
    rgb_mosaic   3 markers packed into R/G/B per cell, lossless (see targets.py)

No pretrained weights: the flow U-Net trains from scratch. The latent / VAE
variant is ``configs.orion_flow_vae_19ch.py``.

    python scripts/train_flow.py --config configs.orion_flow_pixel_19ch \
        --out runs/orion_flow_pixel_19ch
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

from configs.orion_nested_unet_19ch import ORION_MARKERS

CONFIG = Config(
    name="orion_flow_pixel_19ch",
    seed=0,
    output_dir="runs/orion_flow_pixel_19ch",
    data=DataConfig(
        manifest=os.environ.get("MMED_MANIFEST", "data/orion/manifest.csv"),
        patch_size=256,
        num_channels=len(ORION_MARKERS),
        channel_names=ORION_MARKERS,
        binarize="none",
        otsu_per_channel=False,
        min_tissue_frac=0.0,
        min_total_activation=0.0,
        num_workers=12,
        batch_size=16,
        eval_batch_size=32,
        augment=True,
    ),
    model=ModelConfig(
        arch="flow_unet",
        num_channels=len(ORION_MARKERS),
        flow_base_channels=32,
        flow_levels=3,
        flow_representation="rgb_mosaic",  # mosaic | rgb_mosaic | channels
        flow_sample_steps=1,
        flow_use_vae=False,               # latent flow via SD VAE (WIP)
    ),
    loss=LossConfig(),                    # flow uses velocity MSE, not dice+BCE
    train=TrainConfig(
        epochs=40,
        lr=3e-4,
        weight_decay=1e-4,
        amp="bf16",
        ema=False,
    ),
    eval=EvalConfig(threshold=0.5, window=8, compute_cell_f1=True),
)