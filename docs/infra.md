# mmed Infra：训练/推理/评测/分析/可视化 一体化工具链

> 目标：帮助研究者（人 **和 AI Agent**）发现本质、快速迭代实验、验证想法、跑常见 baseline。
> 核心抽象：每一个 experiment 是一个可证伪的契约：
> `(假设 + 预言) + (config + 数据) → 统一指标 → 裁决`。
> Infra 的职责是让这个契约**便宜、可复现、可查询、可追溯**。

## 1. 设计取向：单入口 CLI + 追加式账本

- **单入口 CLI**：`mmed <command>`（`python -m mmed <command>`），跑一次 `mmed --help`
  即可看到全部能力面。人点得动，agent 也调得动——**禁 notebook**，一切以命令行呈现。
- **追加式账本**：所有实验写进 `experiments/ledger.jsonl`，人和 agent 都能查
  「已经试过什么、预言是什么、被证实还是证伪」，不必重读历史。

## 2. 目录布局

```
mmed/                   # 核心库
  config.py  data.py  patchops.py  losses.py  metrics.py  engine.py  models/
  targets/              # 可插拔目标构造（二值 / 密度场 / 每细胞实例 / 校准分布）
  baselines/            # drop-in baseline 配方（nested_unet / vit_fm / flow / diffusion / gbdt / pix2pix）
  cellfeat/             # 细胞形态特征抽取（喂 ceiling oracle 与下游）
scripts/                # CLI 工具（每个一个文件，argparse，幂等，输出 JSON）
  train.py  evaluate.py  prepare_data.py  plot_history.py
  infer.py                      # 检查点 → 预测 .npz
  analyze/ceiling.py            # 信息天花板 oracle（逐 marker 形态 F1）
  analyze/coexpression.py       # marker 共表达/互斥矩阵 + 条件概率
  analyze/balance.py            # 逐 marker 阳性率 / 长尾
  analyze/spatial_autocorr.py   # 逐 marker 空间聚类度
  analyze/entropy.py            # marker 间互信息 / 层次
  analyze/cellfeat.py           # 细胞形态特征落盘（缓存）
  viz/overview.py  viz/window.py  viz/patches.py  viz/density.py  viz/curves.py
  qc.py                         # 数据质量（tissue/空块/染色）
configs/                # 实验 config（config-as-code，--override 可改）
experiments/            # 账本 + 每轮产物（按 id 归档）
docs/
```

## 3. CLI 命令面

| 命令 | 说明 | 例子 |
|---|---|---|
| `mmed train` | 训练（`--tier cpu/gpu1/gpu8` 显式成本档） | `mmed train --config cfg --override train.epochs=40 --tier gpu8` |
| `mmed infer` | 用检查点对 manifest 推理，写预测 `.npz` | `mmed infer --checkpoint runs/x/best.pt --split test` |
| `mmed eval` | canonical 统一评测 | `mmed eval --config cfg` |
| `mmed analyze <sub>` | 数据 + 本质分析 | `mmed analyze ceiling --manifest ...` |
| `mmed viz <sub>` | 可视化 | `mmed viz curves --run runs/x` |
| `mmed data <sub>` | 数据链 | `mmed data build-targets --builder density` |
| `mmed baseline <sub>` | 一键 baseline | `mmed baseline run vit_fm` |
| `mmed exp <sub>` | 账本 | `mmed exp new --hypothesis "..." --prediction "..."` |

## 4. AI-Agent 友好契约（硬规则）

1. **CLI 优先**：每个能力是 `python -m mmed <cmd>`，可被 agent 直接调用。
2. **自描述**：每个子命令 `--help` 写清 in/out 路径；输入输出是显式文件/JSON。
3. **统一结果 schema**：所有 `eval`/`analyze` 输出同一份 JSON，agent 可程序化 diff 两轮。
4. **账本机器可读、追加式**：`experiments/ledger.jsonl`，见下 schema。
5. **幂等 + hash 缓存**：目标/细胞特征/分析产物按内容 hash 落盘，命中即秒回。
6. **可组合原子工具**：`data build-targets → train → infer → eval` 可串 pipeline。
7. **config-as-code + 单一 override**：agent 可程序化生成/微调 config，全程可复现。
8. **成本分档显性化**：不会为一次证伪浪费 8 卡。

## 5. 账本 schema（`experiments/ledger.jsonl`，每行一条）

```json
{
  "id": "ceiling-2026-1209-01",
  "ts": "2026-12-09T18:00:00+08:00",
  "hypothesis": "FOXP3 密集 F1 天花板接近 base rate → 信息缺失，非类不平衡",
  "prediction": "ceiling_f1 - base_rate_f1 < 0.05",
  "config": "configs/orion_vit_19ch.py",
  "config_hash": "sha256:...",
  "data_hash": "sha256:...",
  "kind": "analyze|train|infer|eval",
  "tier": "cpu|gpu1|gpu8",
  "result": { "main": 0.0, "per_marker": {} },
  "verdict": "confirm|refute|inconclusive",
  "notes": ""
}
```

## 6. 统一结果 schema（`eval`/`analyze` 输出）

```json
{
  "overall": {
    "dice_mean": 0.0, "density_spearman_mean": 0.0, "density_mae_mean": 0.0,
    "cell_f1": 0.0, "coexpression_violation": 0.0, "ece": 0.0, "brier": 0.0,
    "score": 0.0
  },
  "per_marker": {
    "Pan_CK": {"dice": 0.0, "spearman": 0.0, "cell_f1": 0.0,
               "ceiling_f1": 0.0, "base_rate_f1": 0.0, "layer": "architecture"}
  }
}
```

`per_marker.layer` 由 `ceiling` 分析得出（architecture / spatial-prior / identity-blind），
这是「本质」的机读表示，后续 propose 直接消费它。

## 7. 建设路线（跟随研究，不堆料）

1. **baseline zoo**（先复现经典方法，见 `docs/baselines.md`）：NestedUNet ✅、ViT-FM、pix2pix、CNN-U-Net、Flow、Diffusion、GBDT-oracle。
2. **统一评测 + 账本**：`mmed eval` + `mmed exp`，让所有 baseline/消融落同一张表。
3. **信息天花板**：`mmed analyze ceiling`（只需 CPU + 已有 mask/CSV），得出三层划分。
4. **目标可插拔**：`targets/`，目标形态消融变便宜。
5. **按消融 2–4 补 analyze/viz**：coexpression / balance / spatial_autocorr / entropy。
6. **propose + 验证**：谱系感知 + 信息校准的预测，用统一 schema 证明「本质上更好、且知道为什么」。

## 8. 成功度量

- **「假设 → 裁决」端到端耗时**（越小越好）。
- **agent 不看文档可独立跑完一轮消融的比例**（越高越好）。
不度量「工具数量」。