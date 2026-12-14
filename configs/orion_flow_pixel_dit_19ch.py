"""Orion-CRC, 19-channel targets — rectified-flow pixel baseline, DiT backbone.

Same data/targets as ``orion_flow_pixel_19ch`` but the flow network is a
Diffusion Transformer (``RectifiedFlowDiT``) instead of a U-Net. DiT is most
natural in latent space; in pixel space it defaults to ``channels`` (256² ->
32² tokens at patch 8), which keeps the cross-marker co-location too.

    python scripts/train_flow.py --config configs.orion_flow_pixel_dit_19ch \
        --out runs/orion_flow_pixel_dit_19ch
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

from configs.orion_nested_unet_19ch import ORION_MARKERS

CONFIG = Config(
    name="orion_flow_pixel_dit_19ch",
    seed=0,
    output_dir="runs/orion_flow_pixel_dit_19ch",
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
        arch="flow_dit",
        num_channels=len(ORION_MARKERS),
        flow_representation="channels",  # 256² -> 32² tokens at patch 8
        flow_sample_steps=1,
        flow_use_vae=False,
        flow_dit_patch=8,
        flow_dit_hidden=384,
        flow_dit_depth=12,
        flow_dit_heads=8,
    ),
    loss=LossConfig(),
    train=TrainConfig(
        epochs=40,
        lr=3e-4,
        weight_decay=1e-4,
        amp="bf16",
        ema=False,
    ),
    eval=EvalConfig(threshold=0.5, window=8, compute_cell_f1=True),
)