# 本质发现 #1：H&E 可见信息是逐 marker 表现的上限

日期：2026-12-09 · 实验：`scripts/ceiling_oracle.py`（信息天花板 oracle）

## 结论一句话

**dense 模型的逐 marker 表现被「该 marker 能从 H&E 可见信息里拿到多少」这个天花板锁死。**
量化：形态天花板 F1 与 dense 模型 test dice 的 Pearson 相关 **r = 0.915**（除去核复染对照 Hoechst）。

## 方法

- 特征：仅 H&E/核掩码可见 —— 核形态（Area/MajorAxis/MinorAxis/Ecc/Solidity/Extent）+ 局部细胞密度。
- 模型：`HistGradientBoostingClassifier`（sample_weight 平衡），train=CRC01+CRC06（2.72M 细胞），test=CRC08（1.15M 细胞）。
- 标签：与训练目标一致的 per-marker Otsu(log1p) 阳性。
- 指标：细胞级 F1。

## 三层划分（按形态天花板 F1）

| 层 | 阈值 | marker |
|---|---|---|
| **身份盲** | F1 < 0.10 | FOXP3 0.045、CD20 0.069、CD8a 0.069、CD31 0.108 |
| **中间** | 0.10–0.30 | CD163 0.20、Argo550 0.21、AF1 0.23、CD4 0.23、Ki67 0.26、CD68 0.25、CD3e 0.26 |
| **形态可预测** | > 0.30 | PD-L1 0.34、CD45RO 0.37、SMA 0.383、Pan-CK 0.45、CD45 0.50、PD-1 0.52、E-cadherin 0.57 |

## 关键证据（与 dense 模型对齐）

- **身份盲组 {FOXP3, CD20, CD8a, CD31} = 我们、MIPHEI-ViT、Oh et al. 三家都最崩的 marker**（我们 test dice：0.001/0.041/0.128/0.154）。
- **形态可预测组 = 三家都做得最好的 marker**（我们 dice 0.767/0.631/0.58/0.39/0.43/0.38）。
- r = 0.915：模型表现 ≈ 天花板，**不是模型问题，是信息上限**。

## 附加发现

- **Hoechst**（核复染对照）：形态天花板 ≈ trivial（0.677 vs 0.678）→ 身份盲。原因是其 Otsu 阳性 = 「核染色亮不亮」，与细胞类型无关。
  **含义**：Hoechst 不该当 marker 做逐细胞二值目标，应作「核检测/分割」通道。
- **局部密度特征几乎无增益**（morph ≈ +dens）：我这版密度是「总细胞拥挤度」，不含「具体哪类细胞在哪」的空间先验。
  **含义**：真正的「空间先验层」（T 细胞聚在边缘/TLS）要靠 H&E 颜色+纹理+上下文来建模，这正是 dense 模型靠 256² receptive field 做的事。

## 诚实边界与下一步

1. 本 oracle 未加 H&E **颜色/纹理**特征 → 是 H&E 信息下界；中游 marker（CD3e/CD4/Ki67）的「真」天花板更高。
2. 下一步补充：读 H&E WSI 在每个核 mask 下的强度/纹理，得到更完整的 H&E 天花板。
3. 由此导出的 propose：**对「身份盲层」停止逐像素外推，输出校准分布/先验；把「形态可预测层」交给确定性分割；「中间层」用 H&E 上下文 + 跨 marker 谱系约束**（见 `docs/infra.md` 目标）。