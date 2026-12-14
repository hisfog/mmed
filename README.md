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

![Method roadmap](docs/method_roadmap.png)

## Supported models / methods

| Method | `arch` | config | Notes |
|---|---|---|---|
| NestedU-Net (baseline) | `nested_unet` | `orion_nested_unet_19ch` | U-Net++ dense skip connections, direct regression |
| ViT + DenseDecoder | `vit_dpt` | `orion_vit_19ch` | pathology ViT encoder + high-res conv stem decoder |
| Flow-UNet (pixel) | `flow_unet` | `orion_flow_pixel_19ch` | rectified flow + v-prediction, pixel space |
| Flow-UNet (latent) | `flow_unet` | `orion_flow_vae_19ch` | flow on the SD-VAE 4-channel latent |
| Flow-DiT (pixel) | `flow_dit` | `orion_flow_pixel_dit_19ch` | adaLN-Zero DiT |
| Flow-DiT (latent) | `flow_dit` | `orion_flow_vae_dit_19ch` | latent DiT flow |
| SD2-structure · marker-wise | `sd2_markerwise` | `orion_sd2_markerwise_19ch` | marker one-hot via cross-attention |
| SDXL · marker-wise | `sdxl_markerwise` | `orion_sdxl_markerwise_19ch` | pretrained SDXL UNet (fp16) |

Open pretrained base models: `dinov2-large` (ViT encoder), `sd-vae-ft-mse` (VAE),
SDXL-base UNet (marker-wise).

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

## Data preparation (Orion-CRC)

```bash
python scripts/orion_prepare.py --raw <orion-crc> --out <out>  # register + tile + cell-level Otsu targets
export MMED_MANIFEST=<out>/manifest.csv                         # training reads this manifest
```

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
scripts/           train.py · orion_prepare.py · orion_download.py · …
```

## Reference

Valanarasu, J.M.J., et al. *Multimodal AI generates virtual population for tumor
microenvironment modeling.* Cell 189, 386–400 (2026).