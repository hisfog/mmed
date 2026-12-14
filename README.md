# mmed — H&E → virtual-mIF Training Infra

H&E（苏木精-伊红染色）→ 19 通道虚拟多重免疫荧光（virtual mIF）的训练基础设施。

统一入口一个 config 一个实验：

```bash
python scripts/train.py --config <cfg> [--override k=v ...]
```

DDP 多卡、`--override` 字段覆盖、断点续训。数据基于 Orion-CRC（41 张 CRC WSI、19 个蛋白 marker、H&E 已配准、细胞级表）。

## 支持的方法 / 模型

| 方法 | `arch` | config | 说明 |
|---|---|---|---|
| NestedU-Net（基线） | `nested_unet` | `orion_nested_unet_19ch` | U-Net++ 密集跳跃，直接回归 |
| ViT + DenseDecoder | `vit_dpt` | `orion_vit_19ch` | 病理 ViT 编码器 + 高分辨率 conv stem 解码 |
| Flow-UNet（pixel） | `flow_unet` | `orion_flow_pixel_19ch` | rectified flow + v-pred，像素空间 |
| Flow-UNet（latent） | `flow_unet` | `orion_flow_vae_19ch` | SD-VAE 4ch latent 上流 |
| Flow-DiT（pixel） | `flow_dit` | `orion_flow_pixel_dit_19ch` | adaLN-Zero DiT |
| Flow-DiT（latent） | `flow_dit` | `orion_flow_vae_dit_19ch` | latent DiT 流 |
| SD2 结构 · marker-wise | `sd2_markerwise` | `orion_sd2_markerwise_19ch` | marker one-hot cross-attn 注入 |
| SDXL · marker-wise | `sdxl_markerwise` | `orion_sdxl_markerwise_19ch` | 预训练 SDXL UNet fp16 |

开放式预训练基模：dinov2-large（ViT 编码器）、sd-vae-ft-mse（VAE）、SDXL-base UNet（marker-wise）。

## 方法路线

```mermaid
flowchart TD
    HE(["H&E · 256² × 3"])
    HE --> DET
    HE --> GEN
    HE --> MW
    DET(["deterministic<br/>NestedUNet / ViT-FM → decoder"])
    GEN(["generative · rectified flow<br/>ε⊕H&E → UNet / DiT (pixel / latent) → Euler → decode"])
    MW(["marker-wise (Oh et al.)<br/>SD2 / SDXL · marker one-hot → stage1 / stage2"])
    DET --> OUT
    GEN --> OUT
    MW --> OUT
    OUT(["19-ch cell map<br/>channels · mosaic · rgb_mosaic"])
```

分页详图（pixel/latent、mosaic/channels）见 `docs/orion_methods.html`。

## 目标表示

| 表示 | 形状 | 说明 |
|---|---|---|
| `channels` | (19, H, W) | 逐像素对齐，保留跨 marker 共定位 |
| `mosaic` | 灰度网格 | 19 格、每格一个 marker 的单通道大图 |
| `rgb_mosaic` | RGB 网格 | 每格 3 个 marker 打包进 R/G/B，无损，可复用 RGB VAE |

## 训练

```bash
# 单卡
python scripts/train.py --config configs.orion_nested_unet_19ch

# 8 卡 DDP
torchrun --nproc_per_node=8 scripts/train.py --config configs.orion_nested_unet_19ch

# 覆盖任意字段（dotted path，按现有字段做类型强校验）
python scripts/train.py --config configs.orion_flow_pixel_19ch \
    --override train.epochs=40 data.batch_size=8 model.flow_representation=channels
```

marker-wise 阶段切换（`orion_sd2_markerwise_19ch` / `orion_sdxl_markerwise_19ch`）：

```bash
--override model.flow_stage=1 model.flow_marker_batch=true   # stage1 · 复制 batch 版
--override model.flow_stage=1 model.flow_marker_batch=false  # stage1 · 逐 marker loop 版
--override model.flow_stage=2                                # stage2 · 单步 + pixel L1/L2
```

## 数据准备（Orion-CRC）

```bash
python scripts/orion_prepare.py --raw <orion-crc> --out <out>   # 配准 + 分块 + 细胞级 Otsu 目标
export MMED_MANIFEST=<out>/manifest.csv                          # 训练据此读数据
```

## 评估指标

`dice` · `window_pearson`（局部窗口相关性） · `density_mae` + `density_spearman`（细胞密度） · `cell_f1`（单细胞检测）。checkpoint 选择以 `score = mean(dice, density_spearman)` 为准。

## 目录结构

```
mmed/
  config.py        typed dataclasses · loader · --override
  data.py          manifest 数据集 · Otsu · 增强 · loaders
  targets.py       mosaic / rgb_mosaic ↔ channels 转换
  models/          unet.py · vit.py · flow.py · sd2.py · sdxl.py · decoder.py
  flow_adapter.py  rectified-flow 训练 / 采样
  sd2_adapter.py   marker-wise stage1 / stage2
  engine.py        train loop · EMA · DDP · checkpoint
  metrics.py       dice / pearson / density / cell_f1
configs/           orion_*_19ch.py
scripts/           train.py · orion_prepare.py · orion_download.py · …
```

## 参考

Valanarasu, J.M.J., et al. *Multimodal AI generates virtual population for tumor microenvironment modeling.* Cell 189, 386–400 (2026).