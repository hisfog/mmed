"""Orion-CRC, 19-channel targets — SDXL pretrained U-Net, marker-wise.

The pretrained SDXL UNet (fp16) drives the marker-wise diffusion scheme: one
marker at a time, H&E and the single marker share the SD VAE latent (conv_in
4->8), the marker one-hot is injected into the time embedding via SDXL's
``text_embeds``/``addition_embed`` (the most faithful to Oh et al.), DDPM
v-prediction loss + DDIM sampling.

    python scripts/train.py --config configs.orion_sdxl_markerwise_19ch \
        --override model.flow_sdxl_small=true      # CPU smoke (shrunken UNet)
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

from configs.orion_nested_unet_19ch import ORION_MARKERS

CONFIG = Config(
    name="orion_sdxl_markerwise_19ch",
    seed=0,
    output_dir="runs/orion_sdxl_markerwise_19ch",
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
        arch="sdxl_markerwise",
        num_channels=len(ORION_MARKERS),
        flow_representation="channels",  # marker-wise: single marker, no montage
        flow_sample_steps=20,            # DDIM steps
        flow_use_vae=True,
        flow_vae_path=os.environ.get(
            "SD_VAE_PATH",
            "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/models/stabilityai__sd-vae-ft-mse",
        ),
        flow_sdxl_path=os.environ.get(
            "SDXL_UNET_PATH",
            "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/models/stabilityai__sdxl-base-1.0",
        ),
        flow_sdxl_small=False,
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