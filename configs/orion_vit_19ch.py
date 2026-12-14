"""Orion-CRC, 19-channel targets — pathology foundation-model encoder.

Same data and targets as ``orion_nested_unet_19ch``; only the backbone
changes. The default encoder here is ``facebook/dinov2-large``: it is public
and needs no gated-weights token, which makes it the safe first run. Swap
``model.encoder`` for the pathology backbones once HF access is sorted:

    hf:MahmoodLab/UNI2-h            ViT-g, 1536-d   (gated)
    hf:MahmoodLab/UNI              ViT-L/16, 1024-d (gated)
    hf:prov-gigapath/prov-gigapath ViT-g/14         (public)
    hf:paige-ai/Virchow2           ViT-H/14         (gated)
    hf:facebook/dinov2-large       natural-image control (this default)
    scratch                        same ViT, no pretraining

When switching to a 1536-d encoder, also set embed_dim=1536.
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

from configs.orion_nested_unet_19ch import ORION_MARKERS

CONFIG = Config(
    name="orion_vit_19ch",
    seed=0,
    output_dir="runs/orion_vit_19ch",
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
        arch="vit_dpt",
        encoder="hf:facebook/dinov2-large",
        encoder_size=224,
        encoder_patch_size=14,
        embed_dim=1024,
        encoder_depth=24,
        tap_fractions=(0.25, 0.5, 0.75, 1.0),
        freeze_encoder=True,
        lora_rank=0,
        decoder_dim=128,
        use_hr_stem=True,
        hr_stem_channels=(32, 64, 128),
        num_channels=len(ORION_MARKERS),
    ),
    loss=LossConfig(
        dice_weight=1.0,
        bce_weight=0.5,
        ignore_empty_channels=True,
    ),
    train=TrainConfig(
        epochs=20,
        lr=3e-4,
        encoder_lr_scale=0.1,
        weight_decay=0.05,
        warmup_epochs=1.0,
        amp="bf16",
        ema=True,
        eval_every_epochs=1,
    ),
    eval=EvalConfig(
        threshold=0.5,
        window=8,
        skip_blank_windows=True,
        compute_cell_f1=True,
    ),
)
