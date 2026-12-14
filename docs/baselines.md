# Baseline Zoo：经典方法复现清单

> 在提出「本质上更好」的方法之前，先把经典方法全部复现到同一口径下，形成完整对照带。
> 复现顺序 = 从便宜到贵、从已有到缺失。所有 baseline 走统一 `mmed eval`，落进同一张表。

## 1. Baseline 总表

| baseline | 家族 | 状态 | 对什么 |
|---|---|---|---|
| NestedUNet | 经典 CNN（GigaTIME 参考） | ✅ 已跑 | 无预训练下限 |
| U-Net + ResNet50 / ConvNeXt-v2 | 经典 CNN 编码器 | ❌ 缺 | 非 FM 密集基线 |
| pix2pix（cGAN） | 经典生成式 I2I | ❌ 缺 | 对抗生成基线（两篇论文的公共 baseline） |
| ViT-FM + DenseDecoder | 确定性病理基模 | 🟡 config 已写，未跑 | ≈ MIPHEI-ViT |
| Flow Matching（rectified flow） | 生成式 | ❌ 缺 | 用户要的流动基线 |
| Diffusion（Palette / marker-wise LDM） | 生成式 | ❌ 缺 | Oh et al. 线 |
| GBDT / MLP on cell features | 非参形态模型 | ❌ 缺 | **形态天花板 oracle** |

## 2. 各 baseline 定义与关键实现点

### 2.1 NestedUNet ✅
- 文件：`configs/orion_nested_unet_19ch.py`；dice+BCE，宏平均。
- 首轮结果（CRC01 train / CRC06 val / CRC08 test）：test density-Spearman 0.640 / dice 0.351。
- 角色：下限，衡量「换编码器/换生成式到底买来多少」。

### 2.2 U-Net + ResNet50 / ConvNeXt-v2（❌ 新增）
- 经典 CNN 编码器 + 上采样解码，MSE 或 dice+BCE 双头。
- 承上启下：和 MIPHEI-ViT 的编码器消融（ResNet50 0.344 F1 → H-Optimus-0 0.438）对齐，复现「病理基模 vs 自然图基模」的差距。

### 2.3 pix2pix / cGAN（❌ 新增）
- 条件 GAN + L1（Isola 2017），逐通道或 19 头。
- 论文公共 baseline；也验证我们既有的「加 GAN 掉点」观察是否在本数据成立。

### 2.4 ViT-FM + DenseDecoder（🟡 复现）
- 文件已写：`configs/orion_vit_19ch.py`（当前 `dinov2-large`）。
- 下一步：换病理基模 `H-Optimus-0` / `UNI2-h` / `prov-gigapath`，接 DenseDecoder + 细胞级目标。
- 角色：确定性主基线，对齐 MIPHEI-ViT（结构 marker 0.88 目标）。

### 2.5 Flow Matching（❌ 新增，重点）
- rectified flow（velocity 预测，直线插值 `x_t = (1-t)x_0 + t·ε`），DiT/UNet 骨干，
  H&E 作条件（复用 ViT-FM 编码特征）。
- 目标：两种——(a) 细胞级二值目标（和其他基线同口径）；(b) 密度场目标（测生成式在密度层的增益）。
- 采样：1–20 步；顺带测「1 步退化」是否也像 Oh et al. 那样不失准——即验证「生成性在此任务冗余」。

### 2.6 Diffusion（❌ 新增）
- 先做轻量 Palette（conditional DDPM，Palette 2022）；若对齐 Oh et al. 再用 marker-wise LDM（但需连续 mIF，成本高，暂缓）。
- 角色：和 Flow 并排，「扩散 vs 流动」在 H&E→mIF 的对照。

### 2.7 GBDT / MLP on cell features（❌ 新增，兼作分析工具）
- `mmed analyze ceiling` 的副产品：ground-truth 核 + 形态特征（面积/形状/H&E 强度/局部密度/compartment）→ 逐 marker 分类器。
- 角色：**形态天花板**，决定每个 marker 属于三层中的哪层。

## 3. 复现顺序（便宜 → 贵）

1. **GBDT ceiling**（CPU，分钟）——不算 GPU baseline，但先跑，给后续定「哪层做满、哪层诚实」。
2. **ViT-FM**（换病理基模跑一轮，GPU1 起步）——补上确定性主 baseline。
3. **U-Net-CNN 编码器**（GPU1）——非 FM 密集基线，便宜。
4. **pix2pix**（GPU1）——经典生成基线。
5. **Flow Matching**（GPU8）——新增生成式，用户点名。
6. **Diffusion**（GPU8，或先 CPU 小图验证）——与 Flow 并排。

## 4. 「跑 baseline」的统一契约

每个 baseline 满足：
1. 一条命令：`mmed baseline run <name> --split ... --tier ...`（或等价的 `mmed train --config configs/baseline_<name>.py`）。
2. 落 `experiments/ledger.jsonl`：config/data/结果/裁决。
3. 输出统一 `eval` schema → 所有人进同一张对照表。

## 5. 复现完成的判据

- 每个 baseline 在 CRC08（test）输出统一 per-marker 表；
- 我们能复现文献观察：结构 marker 各家都好、稀有免疫 marker 各家都崩；
- 由此确认「本质是三层信息分解」在完整 baseline 带下依然成立（而非我们单一模型的特例）。