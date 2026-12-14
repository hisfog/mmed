"""Orion-CRC, 19-channel targets — SD2-structure U-Net, marker-wise (Oh et al.).

Backbone is SD2's UNet *architecture* only (random-init, 865M) — no SD2 weights.
One marker generated at a time; marker id conditions the U-Net via cross-attn;
H&E and the single marker share the SD VAE latent, concatenated (conv_in 4->8);
DDPM v-prediction loss + DDIM sampling.

    python scripts/train.py --config configs.orion_sd2_markerwise_19ch \
        --override model.flow_sd2_small=true      # CPU smoke (shrunken Unet)
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

from configs.orion_nested_unet_19ch import ORION_MARKERS

CONFIG = Config(
    name="orion_sd2_markerwise_19ch",
    seed=0,
    output_dir="runs/orion_sd2_markerwise_19ch",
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
        arch="sd2_markerwise",
        num_channels=len(ORION_MARKERS),
        flow_representation="channels",  # marker-wise: single marker, no montage
        flow_sample_steps=20,            # DDIM steps at inference
        flow_use_vae=True,
        flow_vae_path=os.environ.get(
            "SD_VAE_PATH",
            "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/models/stabilityai__sd-vae-ft-mse",
        ),
        flow_sd2_small=False,
        flow_sd2_path=os.environ.get("SD2_UNET_PATH", ""),  # "" = random init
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