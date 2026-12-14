"""Orion-CRC, 19-channel targets — rectified-flow latent baseline, *pretrained* DiT.

rgb_mosaic -> SD VAE encode -> 4-ch latent (32² for 256 input) -> pretrained
DiT-XL/2 (in-context H&E conditioning, ``mmed.models.flow.DiTFlow``) -> SD VAE
decode -> inverse mapping.

    python scripts/train.py --config configs.orion_flow_dit_pretrained_19ch
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

from configs.orion_nested_unet_19ch import ORION_MARKERS

CONFIG = Config(
    name="orion_flow_dit_pretrained_19ch",
    seed=0,
    output_dir="runs/orion_flow_dit_pretrained_19ch",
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
        flow_representation="rgb_mosaic",  # the VAE consumes the RGB montage
        flow_sample_steps=1,
        flow_use_vae=True,
        flow_vae_path=os.environ.get(
            "SD_VAE_PATH",
            "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/models/stabilityai__sd-vae-ft-mse",
        ),
        flow_dit_path=os.environ.get(
            "DIT_PATH",
            "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/models/facebook__DiT-XL-2-256",
        ),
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