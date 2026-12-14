# mmed — H&E → virtual-mIF Training Infra

Training infrastructure for translating routine H&E into **19-channel virtual
multiplexed immunofluorescence (virtual mIF)**.

One config, one experiment:

```bash
python scripts/train.py --config <cfg> [--override k=v ...]
```

DDP multi-GPU, `--override` field overrides, checkpoint resume. Data: Orion-CRC
(41 CRC whole-slide images, 19 protein markers, registered H&E, cell-level tables).

## Method roadmap

```
                          H&E  (256² × 3)
                              |
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
 ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
 │   Deterministic  │ │   Generative     │ │   Marker-wise    │
 │   NestedUNet /   │ │   rectified flow │ │   (Oh et al.)    │
 │   ViT-FM         │ │   UNet / DiT     │ │   SD2 / SDXL     │
 │   → decoder      │ │   pixel / latent │ │   marker one-hot │
 │                  │ │   → Euler→decode │ │   → stage1/…2    │
 └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘
          └───────────────────┼─────────────────────┘
                              ▼
                      19-ch cell map
               channels · mosaic · rgb_mosaic
```

## Install

```bash
pip install -e .               # core: torch, numpy, scipy, pandas, ...
pip install -e '.[hf]'         # transformers backend (dinov2, UNI, ...)
pip install -e '.[wsi]'        # openslide (whole-slide IO)
pip install -e '.[dev]'        # pytest
pip install diffusers          # generative backbones (flow-vae / SD2 / SDXL)
```

## Quick start

No real data needed — synthetic patches smoke the whole train → eval loop in under
a minute:

```bash
python scripts/make_demo_data.py --out data/demo   # synthetic patches + manifest
python scripts/train.py --config configs.smoke      # CPU smoke, vit_dpt scratch
python scripts/evaluate.py --config configs.smoke \
    --checkpoint data/demo/runs/smoke/best.pt --split test
```

## Supported models / methods

Status: `verified` (runs end-to-end) · `wired` (implemented, not yet verified).

| Method | Arch | config | Base model | Status |
|---|---|---|---|---|
| NestedU-Net (baseline) | `nested_unet` | `orion_nested_unet_19ch.py` | — | verified |
| ViT + DenseDecoder | `vit_dpt` | `orion_vit_19ch.py` | `dinov2-large` | wired |
| Flow-UNet (pixel) | `flow_unet` | `orion_flow_pixel_19ch.py` | — | wired |
| Flow-UNet (latent) | `flow_unet` | `orion_flow_vae_19ch.py` | `sd-vae-ft-mse` | wired |
| Flow-DiT (pixel) | `flow_dit` | `orion_flow_pixel_dit_19ch.py` | — | wired |
| Flow-DiT (latent) | `flow_dit` | `orion_flow_vae_dit_19ch.py` | `sd-vae-ft-mse` | wired |
| Flow-DiT (pretrained) | `flow_dit` | `orion_flow_dit_pretrained_19ch.py` | `DiT-XL/2` | wired |
| SD2-structure · marker-wise | `sd2_markerwise` | `orion_sd2_markerwise_19ch.py` | `SD2 (opt.)` | verified |
| SDXL · marker-wise | `sdxl_markerwise` | `orion_sdxl_markerwise_19ch.py` | `SDXL UNet` | wired |

`—` = random init (no pretrained base model); named entries are the base model the
config depends on.

## Base models

| Weight | Used by | Loaded from |
|---|---|---|
| `dinov2-large` | ViT encoder (`vit_dpt`) | auto-download via `model.encoder=hf:facebook/dinov2-large` |
| `sd-vae-ft-mse` | flow latent / marker-wise VAE | local dir via `SD_VAE_PATH` / `model.flow_vae_path` |
| `DiT-XL/2` | flow-DiT (`flow_dit`, `flow_dit_path`) | local dir via `DIT_PATH` / `model.flow_dit_path` |
| `SD2 UNet` (optional) | `sd2_markerwise` | local dir via `SD2_UNET_PATH` / `model.flow_sd2_path` |
| `SDXL UNet` (fp16) | `sdxl_markerwise` | local dir via `SDXL_UNET_PATH` / `model.flow_sdxl_path` |

Flow-UNet / Flow-DiT / SD2 backbones start from scratch (no pretrained weights).

The `hf:` ViT encoder auto-downloads on first use (cached under
`~/.cache/huggingface/hub`; relocate it with `HF_HOME` / `HF_HUB_CACHE`);
`hf:/local/path` reads from disk, `scratch` / `none` skip weights. The VAE / SD2 /
SDXL UNets load from a directory — pre-fetch them (GPU pods have no egress), then
point the path at that dir, or set the env var to an HF repo id to let `diffusers`
download it.

```bash
python scripts/orion_fetch_weights.py --repo facebook/dinov2-large    # -> models/facebook__dinov2-large
python scripts/orion_fetch_weights.py --repo stabilityai/sd-vae-ft-mse
python scripts/orion_fetch_weights.py --repo facebook/DiT-XL-2-256    # DiT transformer
# SD2 UNet (optional, for pretrained sd2_markerwise):
huggingface-cli download stabilityai/stable-diffusion-2-base \
    unet/diffusion_pytorch_model.safetensors unet/config.json \
    --local-dir models/stabilityai__stable-diffusion-2-base
# SDXL: fetch only the fp16 UNet + config (the full repo is ~44 GB)
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 \
    unet/diffusion_pytorch_model.fp16.safetensors unet/config.json \
    --local-dir models/stabilityai__sdxl-base-1.0
```

Set the paths (env var or `--override`):

```bash
export SD_VAE_PATH=models/stabilityai__sd-vae-ft-mse
export DIT_PATH=models/facebook__DiT-XL-2-256
export SD2_UNET_PATH=models/stabilityai__stable-diffusion-2-base   # optional
export SDXL_UNET_PATH=models/stabilityai__sdxl-base-1.0
# or, per run:
--override model.encoder=hf:/path/dinov2 \
           model.flow_vae_path=models/stabilityai__sd-vae-ft-mse \
           model.flow_dit_path=models/facebook__DiT-XL-2-256 \
           model.flow_sd2_path=models/stabilityai__stable-diffusion-2-base \
           model.flow_sdxl_path=models/stabilityai__sdxl-base-1.0
```

Gated repos (H-Optimus-0, SD3, …) require `HF_TOKEN` exported before download.

## Target representations

| Representation | Shape | Notes |
|---|---|---|
| `channels` | (19, H, W) | pixel-aligned, keeps cross-marker co-location |
| `mosaic` | grayscale grid | 19 cells, one marker per cell, single-channel image |
| `rgb_mosaic` | RGB grid | 3 markers packed into R/G/B per cell, lossless, reusable RGB VAE |

## Training

```bash
# single GPU
python scripts/train.py --config configs.orion_nested_unet_19ch

# 8-GPU DDP
torchrun --nproc_per_node=8 scripts/train.py --config configs.orion_nested_unet_19ch

# override any field (dotted path, type-checked against the existing field)
python scripts/train.py --config configs.orion_flow_pixel_19ch \
    --override train.epochs=40 data.batch_size=8 model.flow_representation=channels
```

Marker-wise stage selection (`orion_sd2_markerwise_19ch` / `orion_sdxl_markerwise_19ch`):

```bash
--override model.flow_stage=1 model.flow_marker_batch=true   # stage1 · batched replicate
--override model.flow_stage=1 model.flow_marker_batch=false  # stage1 · per-marker loop
--override model.flow_stage=2                                # stage2 · single-step + pixel L1/L2
```

## Config

Configs are Python modules (typed dataclasses), not YAML. Write one in a file:

```python
# configs/my_config.py
from mmed.config import Config, DataConfig, ModelConfig, TrainConfig

CONFIG = Config(
    name="my_config",
    data=DataConfig(manifest="data/manifest.csv", patch_size=256, num_channels=19),
    model=ModelConfig(arch="vit_dpt", encoder="hf:facebook/dinov2-large", num_channels=19),
    train=TrainConfig(epochs=40),
)
```

Then run it:

```bash
python scripts/train.py --config configs.my_config
```

Override any field from the command line with a dotted path (coerced to the
field's declared type):

```bash
python scripts/train.py --config configs.my_config \
    --override train.epochs=10 model.encoder=scratch data.batch_size=8
```

All fields live in `mmed/config.py` (`DataConfig` / `ModelConfig` / `TrainConfig` /
`LossConfig` / `EvalConfig`). Start from the closest `configs/orion_*_19ch.py` and
change a field.

## Data preparation (Orion-CRC)

```bash
python scripts/orion_prepare.py --raw <orion-crc> --out <out>  # register + tile + cell-level Otsu targets
export MMED_MANIFEST=<out>/manifest.csv                         # training reads this manifest
```

## Evaluation

Training evaluates each epoch already: per-epoch validation metrics append to
`runs/<cfg>/history.json`, and a final test pass writes `runs/<cfg>/test_metrics.json`
(`dice`, `window_pearson`, `density_mae`, `density_spearman`, `cell_f1`).

To re-evaluate a saved checkpoint offline:

```bash
python scripts/evaluate.py --config configs.orion_nested_unet_19ch \
    --checkpoint runs/orion_nested_unet_19ch/best.pt --split test --out runs/eval_report.json
```

## Inference

Stitch a whole slide via tile-level forward passes with Hann-window blending:

```bash
python scripts/infer_slide.py --config configs.orion_nested_unet_19ch \
    --checkpoint runs/orion_nested_unet_19ch/best.pt \
    --slide /path/slide.png --out runs/infer --save-maps
```

Outputs per slide: `<stem>_density.json` (per-channel activation densities) and,
with `--save-maps`, `<stem>_mif.npy` (stitched C×H×W probability maps) for
visualization / downstream analysis.

> Standalone `evaluate.py` / `infer_slide.py` target the deterministic backbones
> (`nested_unet`, `vit_dpt`). The generative backbones (flow / marker-wise) sample
> through their adapters inside the training loop.

## Metrics

`dice` · `window_pearson` (local window correlation) · `density_mae` + `density_spearman`
(cell density) · `cell_f1` (single-cell detection). Checkpoint selection uses
`score = mean(dice, density_spearman)`.

## Layout

```
mmed/
  config.py        typed dataclasses · loader · --override
  data.py          manifest dataset · Otsu · augmentation · loaders
  targets.py       mosaic / rgb_mosaic ↔ channels conversion
  models/          unet.py · vit.py · flow.py · sd2.py · sdxl.py · decoder.py
  flow_adapter.py  rectified-flow train / sample
  sd2_adapter.py   marker-wise stage1 / stage2
  engine.py        train loop · EMA · DDP · checkpoint
  metrics.py       dice / pearson / density / cell_f1
configs/           orion_*_19ch.py
scripts/           train.py · evaluate.py · infer_slide.py · orion_prepare.py · …
```

## Reference

Valanarasu, J.M.J., et al. *Multimodal AI generates virtual population for tumor
microenvironment modeling.* Cell 189, 386–400 (2026).