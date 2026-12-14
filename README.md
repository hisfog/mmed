# mmed — H&E → virtual mIF translation

Virtual multiplex immunofluorescence from routine H&E, built around a **same-domain
pathology foundation model** as the encoder instead of a generative prior.

Reference method: GigaTIME (Valanarasu et al., *Cell* 189, 386–400, 2026) — a
9.16M-parameter NestedUNet trained with Dice+BCE on ~10M paired cells.

## Why this architecture

The reference paper contains two results that argue against the obvious
"bigger generative model" instinct:

| Their experiment | Result | Implication |
|---|---|---|
| 1B-param pretrained ViT-giant backbone | *slight* Dice gain, ~10× compute | pretraining capacity is not the bottleneck |
| CycleGAN (unpaired, generative) | near-random; DAPI Pearson 0.03 vs 0.59 | **paired supervision** dominates, not generative fidelity |

So this repo keeps the single-forward-pass, paired-supervision regime and changes
only the backbone. The bet is that the gain from a foundation model lives in the
*initialization and feature space*, not in diffusion sampling.

The ablation matrix is one config field apart:

| `model.encoder` | What it isolates |
|---|---|
| `hf:facebook/dinov2-large` | natural-image pretraining (domain gap control) |
| `hf:MahmoodLab/UNI` | pathology domain, ViT-L/16 |
| `hf:MahmoodLab/UNI2-h` | pathology domain, ViT-g, 1536-d |
| `hf:prov-gigapath/prov-gigapath` | pathology domain, ViT-g/14 |
| `hf:paige-ai/Virchow2` | pathology domain, ViT-H/14 |
| `scratch` | same architecture, no pretraining |
| `none` | decoder + conv stem only |

## Install

```bash
pip install -e .                 # core
pip install -e '.[hf]'           # transformers backend (recommended)
pip install -e '.[timm,wsi]'     # timm backbones / openslide
pip install -e '.[dev]'          # tests
```

`timm` is optional: the HF backend covers every pathology ViT that ships a
`transformers` interface, and `scratch` needs neither.

## Quick start (no real data needed)

```bash
python scripts/make_demo_data.py --out data/demo
python scripts/train.py --config configs.smoke
python scripts/evaluate.py --config configs.smoke \
    --checkpoint data/demo/runs/smoke/best.pt --split test
```

The demo set is synthetic; it exists to prove the shape contracts, the Otsu
path, the blank filter, and the train→eval→infer loop before you spend GPU
hours on the real thing.

## Real data

**1. Pair and tile.** Registration is *not* reimplemented here — run
[VALIS](https://valis.readthedocs.io/) first (rigid → non-rigid → micro, with
DAPI vs greyscale H&E as the reference pair), then:

```bash
python scripts/prepare_data.py --mode tile \
    --pairs pairs.csv --out data/patches --patch-size 256
python scripts/prepare_data.py --mode qc --manifest data/patches/manifest.csv
```

`pairs.csv` columns: `he_path,mif_path,slide_id,split[,cancer_type]`.

Watch the survival rate. In the reference pipeline only ~49k of ~417k candidate
tile pairs survive registration QC — **about 12%**. If your number is far off,
fix registration before touching the model; it will dominate every result.

**2. Train.**

```bash
python scripts/train.py --config configs.vit_pathology_21ch
```

**3. Evaluate / infer.**

```bash
python scripts/evaluate.py --config configs.vit_pathology_21ch \
    --checkpoint runs/vit_pathology_21ch/best.pt --split test
python scripts/infer_slide.py --config configs.vit_pathology_21ch \
    --checkpoint runs/vit_pathology_21ch/best.pt --slide /path/slide.svs --save-maps
```

**4. Cluster (H200 via rjob).**

```bash
bash scripts/rjob_train.sh configs.vit_pathology_21ch 4
bash scripts/rjob_eval.sh   configs.vit_pathology_21ch /data/mmed/runs/<job>/best.pt
```

The scripts write an entry script to `/data/mmed/jobs/` (the pod cannot see
`/tmp`, and rjob has no `exec`) and mount the workspace over NFS at `/nfs`.
`MMED_MANIFEST` points at the manifest on `/data`; checkpoints go to
`/data/mmed/runs/<job>/`, and re-running the same command resumes from
`last.pt`.

Status: the `rjob submit` flags were accepted by a real submission and
scheduled onto an H200 node. The in-pod half (the workspace's Python over NFS,
torch seeing the GPU) has **not** been verified end to end — run a short 1-GPU
job and read its log first. A pod is billed until it exits or is deleted.

## Config

Configs are **Python modules**, not YAML — every field is a dataclass attribute
with a type annotation, so `Ctrl+Click` on `cfg.train.lr` lands on its
declaration in `mmed/config.py`.

```python
# configs/vit_pathology_21ch.py
CONFIG = Config(
    name="vit_pathology_21ch",
    data=DataConfig(manifest="data/manifest.csv", patch_size=256, ...),
    model=ModelConfig(encoder="hf:MahmoodLab/UNI2-h", freeze_encoder=True, ...),
    ...
)
```

Overrides are dotted paths, type-coerced against the existing field:

```bash
--override train.lr=1e-4 model.encoder=hf:MahmoodLab/UNI \
           model.lora_rank=8 model.tap_fractions=0.3,0.6,1.0
```

A dict-form manifest is also accepted (`CONFIG = {...}`), but the dataclass
form is what gives you IDE navigation.

## Metrics

The reference evaluates at three granularities. This repo implements all three
plus two additions, because Dice alone will let you ship a model that is useless
for the downstream clinical analysis.

| Metric | Level | Why |
|---|---|---|
| `dice` | pixel | the published number; comparable to the paper |
| `pearson` (8×8 windows) | cell | forgives small localization error, rewards cell counts |
| `density_spearman` | patch | ranks patches by activation density |
| `density_mae` | patch | **the quantity the downstream t-tests actually consume** |
| `cell_f1` | instance | connected-component IoU match; catches "right density, wrong place" |

`test_metrics.json` also breaks Dice down by subcellular localization, because
the paper's most stable finding is that nuclear markers translate far better
than cytoplasmic ones (DAPI 0.72 vs ~0.5 elsewhere). A single mean over 21
channels hides that.

Checkpoint selection uses `score = mean(dice_mean, density_spearman_mean)`
rather than Dice alone.

## Design details worth knowing

**The ViT does not see native resolution.** A patch-14 ViT on a 224 crop gives a
16×16 token grid; nuclei are ~10 px. No decoder invents that detail. So the
model has two branches: the ViT carries *what* is in the patch, a small conv
stem (`use_hr_stem`) carries *where* the edges are. They fuse at 1/4 and
upsample once. Turn the stem off to measure what it is worth.

**Resize, don't interpolate position embeddings.** The ViT branch always gets
`encoder_size` (224 by default) so every backbone runs at its pretrained
resolution. Pos-embedding interpolation across the various custom ViT
implementations (UNI2-h's is not standard) is a source of silent breakage.

**Otsu is per-channel and plateau-centred.** Each protein has its own background
level. And between-class variance is flat across a clean bimodal gap, so plain
`argmax` returns the *first* bin of the plateau — at the edge of the low mode,
where any noise flips labels. The implementation takes the middle of the plateau.

**Splits are by `slide_id`, never by patch.** Adjacent tiles from one slide are
nearly identical; a patch-level split leaks them and inflates every metric.

**Empty channels are masked from the Dice term.** On a 21-channel sparse target,
the majority-empty channels otherwise dominate the gradient.

**Overlap-blended WSI stitching.** Hard tile boundaries create straight lines of
activation that show up as spurious structure in entropy/density metrics. Densities
are computed on the stitched map, not averaged per tile.

## Layout

```
mmed/
  config.py        typed dataclasses, loader, --override
  data.py          manifest dataset, Otsu, joint augmentation, loaders
  models/
    vit.py         HF / timm / scratch encoders, LoRA, layer taps
    decoder.py     token fusion + HR stem + dense head
    unet.py        NestedUNet baseline (~9.16M at 21 outputs)
  losses.py        Dice+BCE, optional density-matching term
  metrics.py       dice / windowed Pearson / density / cell F1
  engine.py        train loop, EMA, DDP, checkpointing, evaluation
  inference.py     tiled whole-slide inference with blending
configs/           .py configs (base, vit_pathology, nested_unet, smoke)
scripts/           train / evaluate / infer / prepare_data / demo / rjob
tests/             29 tests, CPU-only
```

## Reference

Valanarasu, J.M.J., Xu, H., Usuyama, N., et al. *Multimodal AI generates virtual
population for tumor microenvironment modeling.* Cell 189, 386–400 (2026).
doi:10.1016/j.cell.2025.11.016 — code and weights at https://aka.ms/gigatime_code
