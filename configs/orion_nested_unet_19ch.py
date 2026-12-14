"""Orion-CRC, 19-channel cell-positivity targets — NestedUNet baseline.

This is the GigaTIME-style reference architecture trained on the Orion-CRC
cohort. Targets are reconstructed from the vendor cell mask + single-cell
quantification table (see ``scripts/orion_prepare.py``): per marker, each cell
is positive/negative by a per-marker Otsu threshold on log1p intensity, and
the positivity is rasterised through the label mask. The dense (C, H, W)
binary target is therefore the same object the reference method scores,
without the 100-GiB mIF WSI download.

Data must already be filtered at build time, hence the zeroed
``min_tissue_frac`` / ``min_total_activation``: re-checking activation would
re-read every patch once at startup for nothing.
"""

from __future__ import annotations

import os

from mmed.config import Config, DataConfig, EvalConfig, LossConfig, ModelConfig, TrainConfig

# Channel order of the Orion 19-plex panel (matches the CSV header order in
# s3://lin-2023-orion-crc/data/CRCxx/P*_S*.csv and markers.csv).
ORION_MARKERS = (
    "Hoechst",
    "AF1",
    "CD31",
    "CD45",
    "CD68",
    "Argo550",
    "CD4",
    "FOXP3",
    "CD8a",
    "CD45RO",
    "CD20",
    "PD-L1",
    "CD3e",
    "CD163",
    "E-cadherin",
    "PD-1",
    "Ki67",
    "Pan-CK",
    "SMA",
)

CONFIG = Config(
    name="orion_nested_unet_19ch",
    seed=0,
    output_dir="runs/orion_nested_unet_19ch",
    data=DataConfig(
        manifest=os.environ.get("MMED_MANIFEST", "data/orion/manifest.csv"),
        patch_size=256,
        num_channels=len(ORION_MARKERS),
        channel_names=ORION_MARKERS,
        # Targets are stored as {0,255} uint8 maps; /255 then >0.5 recovers
        # exact {0,1} — no per-patch thresholding at load time.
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
        arch="nested_unet",
        num_channels=len(ORION_MARKERS),
        unet_base_channels=32,  # ~9.16M params at 19 outputs
    ),
    loss=LossConfig(dice_weight=1.0, bce_weight=0.5, ignore_empty_channels=True),
    train=TrainConfig(
        epochs=40,
        lr=1e-4,
        weight_decay=1e-4,
        amp="bf16",
        ema=False,
    ),
    eval=EvalConfig(threshold=0.5, window=8, compute_cell_f1=True),
)
