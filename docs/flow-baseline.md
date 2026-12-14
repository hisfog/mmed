# 生成式 baseline（Flow Matching / Diffusion）训练方案

> 目标：补上 baseline zoo 里缺失的生成式路线（Flow / 扩散），并**把「生成性在这个任务里是否冗余」做成可证伪的实验**。
> 约束来自 `docs/essence-finding-1.md`（信息天花板）与两篇文献的消融（加 GAN 掉点、1 步退化）。

## 1. 目标表征（flow 什么）

| 目标 | 用途 | 状态 |
|---|---|---|
| 19 通道 cell-level 二值图 {0,1} | v1 主目标，与 NestedUNet/ViT **同口径直接可比** | ✅ 就用这个先跑 |
| 密度场（每 marker 平滑密度） | 本质驱动的变体：mid-tier 的自然目标（density Spearman 是有意义的指标） | 消融 2 |
| 连续 mIF 强度图 | 对齐 Oh et al.，需真 mIF WSI | 暂缓（essence-finding-1 已证明无需） |

## 2. Flow Matching 公式（rectified flow）

- 线性插值：`x_t = (1-t) x_0 + t x_1`，`t ~ U[0,1]`，`x_0 ~ N(0,I)`，`x_1 = target`。
- 参考速度：`v = x_1 - x_0`（rectified flow 下每样本速度方向恒定）。
- 网络预测速度 `v_θ(x_t, t, c)`，损失 `E ‖ v_θ − v ‖²`。
- 采样：Euler ODE，`x_1 ≈ x_t + (1−t) v_θ`，1~N 步。

## 3. 架构（v1 从零训练，无预训练依赖 → 不被权重 gating 卡住）

- **Palette 式 U-Net**：输入 = `concat(x_t 的 19 通道, H&E 3 通道) = 22 通道`。
- 4 级下/上采样，base 64，channel 倍增；时间 `t` 用正弦 embedding + adaLN 调制。
- 条件 `c` = H&E：v1 直接 concat；**变体 B = ViT-FM 编码特征做 cross-attention**（待权重）。
- 好处：纯 conv + 从零训练，8 卡 DDP 直接跑，是 truely-unblocked 的生成基线。

## 4. 损失与平衡

- `velocity MSE`，**逐 marker 逆方差权重**（对齐 HEMIT/MIPHEI 的做法，处理 FOXP3/CD20 长尾，别让 Hoechst 主导梯度）。

## 5. 单步确定性变体（核心可证伪点）

- 固定 `t=1`、`x_0 = 0`（零噪声）→ 退化成**确定性回归器**，只训速度网络的 v(·, t=1)。
- 对照：N 步采样 vs 1 步确定性。**若 1 步 ≈ N 步 → 证明「生成性在本任务冗余」**，Flow 的独特价值只在不确定性/校准，而不是「更准」。

## 6. 训练超参（与 NestedUNet 对齐，保证可比）

- AdamW lr 3e-4、wd 1e-4、cosine、40 epoch、bf16、batch 16/卡 × 8 卡、256² patch、同 19 通道目标、同 manifest。
- 显存预算：19+3 通道 U-Net base64 约几百 MB，8×H200 轻松。

## 7. 消融 + 评测（都进统一 eval schema）

1. **采样步数** `N ∈ {1, 5, 10, 20}` ＋ 1 步确定性 → 生成性冗余？
2. **目标**：二值图 vs 密度场 → 本质驱动的目标形态。
3. **条件**：concat H&E vs ViT-FM 特征（需权重，后置）。
4. **身份盲 marker 校准**：FOXP3/CD20 预测的 ECE/Brier（应当「诚实」而非幻觉）。
5. 与 NestedUNet / ViT-FM / GBDT-ceiling 落同一张逐 marker 表。

## 8. 判定口径

- 逐 marker 与 `ceiling.json` 三层划分对齐。
- 成功标准不是「flow 比 NestedUNet 分高」，而是回答：
  (a) 生成性是否冗余（1 步 vs N 步）；
  (b) 密度场目标是否比二值图更贴合 mid-tier 的本质；
  (c) 身份盲 marker 上 flow 能否给出**校准**（而非更高 F1 的幻觉）。

## 9. 实现清单（待建）

- `mmed/models/flow.py`：RectifiedFlowU-Net（含 time embed + adaLN）。
- `configs/orion_flow_19ch.py`：Flow 训练 config。
- `scripts/train.py` 增加 flow 分支，或独立 `mmed train` flow 路径。
- `mmed/analyze/calibration.py`：ECE/Brier（供消融 4）。