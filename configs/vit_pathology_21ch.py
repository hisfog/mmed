"""The recommended starting point: pathology foundation-model encoder.

This is the configuration argued for in the design note -- a same-domain
pathology ViT as initialization, a dense decoder, a native-resolution conv
stem, one forward pass, and paired supervision throughout.

Swap ``model.encoder`` to run the ablation matrix without touching anything
else:

    hf:MahmoodLab/UNI2-h                 ViT-g, dense spatial features, 1536-d
    hf:MahmoodLab/UNI                    ViT-L/16, 1024-d
    hf:prov-gigapath/prov-gigapath       ViT-g/14, tile-level DINOv2
    hf:paige-ai/Virchow2                 ViT-H/14
    hf:facebook/dinov2-large             natural-image control (domain gap)
    scratch                              same architecture, no pretraining
    timm:vit_large_patch16_224           ImageNet ViT (needs the timm extra)

Memory: UNI2-h is ~1.1B parameters. With ``freeze_encoder=True`` and
``lora_rank=0`` only the decoder trains, which keeps a 256-px, batch-16 run
inside a single 80 GB card. Turn LoRA on (rank 8) when you want the encoder to
adapt but cannot afford full finetuning.
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

CONFIG = Config(
    name="vit_pathology_21ch",
    seed=0,
    output_dir="runs/vit_pathology_21ch",
    data=DataConfig(
        manifest=os.environ.get("MMED_MANIFEST", "data/manifest.csv"),
        patch_size=256,
        num_channels=21,
        binarize="otsu",
        otsu_per_channel=True,
        min_tissue_frac=0.05,
        min_total_activation=16,
        num_workers=12,
        batch_size=16,
        eval_batch_size=32,
        augment=True,
    ),
    model=ModelConfig(
        arch="vit_dpt",
        encoder="hf:MahmoodLab/UNI2-h",
        encoder_size=224,
        encoder_patch_size=14,
        embed_dim=1536,
        encoder_depth=24,
        tap_fractions=(0.25, 0.5, 0.75, 1.0),
        freeze_encoder=True,
        lora_rank=0,
        decoder_dim=128,
        use_hr_stem=True,
        hr_stem_channels=(32, 64, 128),
        num_channels=21,
    ),
    loss=LossConfig(
        dice_weight=1.0,
        bce_weight=0.5,
        ignore_empty_channels=True,
    ),
    train=TrainConfig(
        epochs=40,
        lr=3e-4,
        encoder_lr_scale=0.1,
        weight_decay=0.05,
        warmup_epochs=2.0,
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
