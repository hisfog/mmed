"""Orion-CRC, 19-channel targets — rectified-flow latent baseline (RGB VAE).

Same as ``orion_flow_pixel_19ch`` but the flow runs in the latent space of a
pretrained RGB VAE instead of pixel space:

    19 ch --rgb_mosaic--> RGB montage --SD VAE.encode--> latent (4, H/8, W/8)
          --rectified flow in latent--> latent --SD VAE.decode--> montage
          --inverse mapping--> 19 ch

This is the generative baseline that actually reuses a pretrained generative
prior (the SD VAE), mirroring the latent-diffusion line (Oh et al.). The VAE is
frozen; only the latent flow U-Net trains.

    python scripts/train_flow.py --config configs.orion_flow_vae_19ch \
        --out runs/orion_flow_vae_19ch
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

from configs.orion_nested_unet_19ch import ORION_MARKERS

CONFIG = Config(
    name="orion_flow_vae_19ch",
    seed=0,
    output_dir="runs/orion_flow_vae_19ch",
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
        flow_representation="rgb_mosaic",  # the VAE consumes the RGB montage
        flow_sample_steps=1,
        flow_use_vae=True,
        flow_vae_path=os.environ.get(
            "SD_VAE_PATH",
            "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/models/stabilityai__sd-vae-ft-mse",
        ),
    ),
    loss=LossConfig(),                    # flow uses velocity MSE
    train=TrainConfig(
        epochs=40,
        lr=3e-4,
        weight_decay=1e-4,
        amp="bf16",
        ema=False,
    ),
    eval=EvalConfig(threshold=0.5, window=8, compute_cell_f1=True),
)