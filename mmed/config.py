"""Typed, dataclass-based configuration.

Why not YAML: every field below is a real Python attribute with a type
annotation, so an IDE can jump to definition, autocomplete, and type-check it.
A config file is just a Python module that fills these in, e.g.

    configs/vit_pathology_21ch.py

and is loaded by dotted path or filesystem path.

Loading rules
-------------
* ``load_config("configs.vit_pathology_21ch")`` imports the module.
* ``load_config("configs/vit_pathology_21ch.py")`` loads it from disk.
* The module must expose an object named ``CONFIG`` (or ``config``), which is
  either a :class:`Config` instance or a dict that will be coerced into one.
* ``--override a.b.c=value`` applies dotted-path overrides with type coercion.

Nothing here reads environment variables; experiments are reproducible from
the config object alone, and every run writes the fully-resolved config next to
its checkpoints.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import json
import os
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Sequence


# --------------------------------------------------------------------------- #
# Leaf config sections
# --------------------------------------------------------------------------- #


@dataclass
class DataConfig:
    """Paired H&E / mIF patch data.

    The manifest is a CSV with one row per patch pair and at least the columns
    ``he_path``, ``mif_path`` and ``split`` (train/val/test). ``slide_id`` is
    optional but strongly recommended: patch-level random splitting leaks
    adjacent tiles across splits and inflates every metric.
    """

    manifest: str = ""
    patch_size: int = 256
    num_channels: int = 21
    # Channel names for this dataset, in the order the mIF stack stores them.
    # Empty means "use mmed.MIF_CHANNELS", which is the GigaTIME ordering. Set
    # it whenever the target comes from a different panel (e.g. ORION-CRC), so
    # that per-channel reports are labelled with the real markers instead of
    # the first N GigaTIME names.
    channel_names: tuple = ()
    slide_id_column: str = "slide_id"
    # "otsu" binarizes continuous mIF on the fly (the reference pipeline);
    # "none" assumes the .npy already holds {0,1}.
    binarize: str = "otsu"
    # Optional per-channel override; empty means global Otsu per patch/channel.
    otsu_per_channel: bool = True
    # Drop patches whose tissue fraction is below this (blank background).
    min_tissue_frac: float = 0.05
    # Drop patches with fewer than this many activated pixels in *every*
    # channel; keeps trivially empty tiles out of the loss.
    min_total_activation: int = 16

    num_workers: int = 8
    batch_size: int = 16
    eval_batch_size: int = 32
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 4
    # ImageNet normalization is what every ViT here was pretrained with.
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    # Augmentation. Geometry is applied identically to H&E and mIF; photometric
    # augmentation touches H&E only (mIF brightness is a measurement, not a
    # nuisance variable).
    augment: bool = True
    hflip: float = 0.5
    vflip: float = 0.5
    rot90: bool = True
    color_jitter: float = 0.1
    # Blend pasting of the H&E patch onto itself; cheap stain variation proxy.
    stain_jitter: float = 0.05


@dataclass
class ModelConfig:
    """Backbone + decoder.

    ``arch``:
      * ``vit_dpt``    -- ViT encoder + dense decoder (this repo's hypothesis)
      * ``nested_unet``-- the reference baseline, no pretraining

    ``encoder``:
      * ``hf:<repo_id>``   -- transformers AutoModel (DINOv2, UNI, UNI2-h, ...)
      * ``timm:<name>``    -- timm.create_model (needs the optional timm extra)
      * ``scratch:<dim>``  -- randomly initialized ViT, same architecture
      * ``none``           -- decoder only (used by nested_unet and by ablations)
    """

    arch: str = "vit_dpt"
    encoder: str = "hf:facebook/dinov2-base"
    # Native patch size (what the data loader produces) vs. what the ViT sees.
    # The ViT is resized to ``encoder_size``; the high-res stem keeps native
    # resolution. This avoids positional-embedding interpolation hacks across
    # incompatible custom ViT implementations.
    encoder_size: int = 224
    encoder_patch_size: int = 14
    embed_dim: int = 768
    encoder_depth: int = 12
    # Token layers to tap for the dense decoder, as fractions of depth.
    tap_fractions: tuple = (0.25, 0.5, 0.75, 1.0)
    freeze_encoder: bool = True
    # LoRA on attention projections when freeze_encoder=True. 0 disables.
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_targets: tuple = ("qkv", "q_proj", "k_proj", "v_proj", "query", "key", "value")
    grad_checkpoint: bool = False

    decoder_dim: int = 128
    # A conv stem at native resolution. A ViT with patch 14 operating on a 224
    # input produces a 16x16 token grid; nuclei are ~10px. Without this branch
    # the decoder is upsampling semantics, not detail.
    use_hr_stem: bool = True
    hr_stem_channels: tuple = (32, 64, 128)
    dropout: float = 0.0

    # nested_unet baseline
    unet_base_channels: int = 32

    num_channels: int = 21

    # rectified-flow generative baseline (see docs/flow-baseline.md)
    flow_base_channels: int = 16
    flow_levels: int = 3
    # mosaic = grayscale montage; rgb_mosaic = 3-into-1-RGB lossless montage;
    # channels = pixel-aligned (C,H,W) tensor
    flow_representation: str = "mosaic"
    flow_sample_steps: int = 1
    flow_use_vae: bool = False  # latent flow via a pretrained RGB VAE
    flow_vae_path: str = ""     # local dir or HF repo id for the VAE

    # DiT backbone (arch="flow_dit"); most natural in latent space
    flow_dit_patch: int = 2
    flow_dit_hidden: int = 384
    flow_dit_depth: int = 6
    flow_dit_heads: int = 6
    flow_dit_path: str = ""       # optional pretrained DiT dir ("" = scratch RectifiedFlowDiT)

    # SD2-structure marker-wise backbone (arch="sd2_markerwise"); random-init
    flow_sd2_small: bool = False  # True = shrunken Unet for CPU smoke
    flow_sd2_path: str = ""      # optional pretrained SD2 UNet dir ("" = random init)

    # SDXL pretrained marker-wise backbone (arch="sdxl_markerwise")
    flow_sdxl_path: str = ""     # local dir holding SDXL unet/ (fp16)
    flow_sdxl_small: bool = False  # True = shrunken text_time Unet for CPU smoke

    # marker-wise diffusion training knobs (SD2Adapter)
    flow_stage: int = 1           # 1 = DDPM v-pred; 2 = single-step + pixel L1/L2
    flow_marker_batch: bool = False  # True = replicate H&E xM, one forward (paper)
    flow_ft_lambda: float = 1.0   # Stage-2 pixel loss weight (L1 vs L2); Orion=1.0


@dataclass
class LossConfig:
    """Dice + BCE, macro-averaged over channels to match the reference.

    ``ignore_empty_channels`` drops channels with no positive pixel in the GT
    patch from the Dice term. Without it, on a 21-channel sparse target the
    Dice gradient is dominated by the (majority) empty channels.
    """

    dice_weight: float = 1.0
    bce_weight: float = 0.5
    smooth: float = 1.0
    ignore_empty_channels: bool = True
    # Optional hard-negative weighting on sparse channels.
    pos_weight: float = 1.0


@dataclass
class TrainConfig:
    epochs: int = 40
    lr: float = 3e-4
    encoder_lr_scale: float = 0.1
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.999)
    warmup_epochs: float = 2.0
    scheduler: str = "cosine"
    min_lr_ratio: float = 0.01
    grad_clip: float = 1.0
    amp: str = "bf16"
    accum_steps: int = 1
    ema: bool = False
    ema_decay: float = 0.999

    log_every: int = 50
    eval_every_epochs: int = 1
    save_every_epochs: int = 5
    keep_last: int = 3


@dataclass
class EvalConfig:
    threshold: float = 0.5
    # Window (pixels) for the cell-level correlation metric.
    window: int = 8
    # Skip blank windows so background does not inflate the score.
    skip_blank_windows: bool = True
    compute_cell_f1: bool = True
    # Minimum connected-component size (pixels) to count as a cell.
    min_cell_pixels: int = 10


@dataclass
class Config:
    name: str = "default"
    seed: int = 0
    output_dir: str = "runs/default"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ---- serialization -------------------------------------------------- #

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return _coerce(cls, d)


# --------------------------------------------------------------------------- #
# Coercion / loading
# --------------------------------------------------------------------------- #

_TYPE_HINTS: dict[type, tuple] = {
    int: (int,),
    float: (float, int),
    bool: (bool,),
    str: (str,),
}


def _coerce_value(current: Any, new: Any) -> Any:
    """Convert ``new`` toward the type of ``current`` (used by --override)."""
    if current is None:
        return new
    if isinstance(current, bool):
        if isinstance(new, str):
            return new.lower() in ("1", "true", "yes", "on")
        return bool(new)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(new)
    if isinstance(current, float):
        return float(new)
    if isinstance(current, str):
        return str(new)
    if isinstance(current, (tuple, list)):
        if isinstance(new, str):
            new = [p.strip() for p in new.split(",") if p.strip()]
        out = []
        for v in new:
            # Reuse the element type of the existing tuple.
            out.append(_coerce_value(current[0], v) if current else v)
        return tuple(out)
    return new


def _coerce(dc_type: type, d: dict) -> Any:
    """Recursively build a dataclass from a plain dict."""
    if not dataclasses.is_dataclass(dc_type):
        return d
    kwargs = {}
    for f in dataclasses.fields(dc_type):
        if f.name not in d:
            continue
        val = d[f.name]
        ft = f.type
        # Dataclass field types are strings under `from __future__ import
        # annotations`; resolve against the module's globals.
        if isinstance(ft, str):
            ft = _resolve_type(ft, dc_type)
        if isinstance(ft, type) and dataclasses.is_dataclass(ft) and isinstance(val, dict):
            kwargs[f.name] = _coerce(ft, val)
        else:
            kwargs[f.name] = val
    return dc_type(**kwargs)


def _resolve_type(name: str, owner: type) -> Any:
    mod = sys.modules.get(owner.__module__)
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return {"int": int, "float": float, "str": str, "bool": bool}.get(name, Any)


def load_config(spec: str) -> Config:
    """Load a config from a dotted module path or a ``.py`` file path."""
    if spec.endswith(".py") or os.path.sep in spec:
        path = os.path.abspath(spec)
        if not os.path.exists(path):
            raise FileNotFoundError(f"config not found: {path}")
        module_name = f"_mmed_config_{abs(hash(path))}"
        module = types.ModuleType(module_name)
        module.__file__ = path
        source_dir = os.path.dirname(path)
        if source_dir not in sys.path:
            sys.path.insert(0, source_dir)
        with open(path) as f:
            code = compile(f.read(), path, "exec")
        exec(code, module.__dict__)
    else:
        module = importlib.import_module(spec)

    obj = getattr(module, "CONFIG", None)
    if obj is None:
        obj = getattr(module, "config", None)
    if obj is None:
        raise AttributeError(
            f"{spec} must define a module-level `CONFIG` (a Config instance)."
        )
    if isinstance(obj, dict):
        obj = Config.from_dict(obj)
    if not isinstance(obj, Config):
        raise TypeError(f"{spec}.CONFIG must be a Config, got {type(obj).__name__}")
    # A dotted-path import is cached by Python, so `CONFIG` is one shared
    # object per process. Hand out a copy: otherwise an override applied to one
    # load silently leaks into every later load of the same config.
    return copy.deepcopy(obj)


def apply_overrides(cfg: Config, overrides: Sequence[str]) -> Config:
    """Apply ``a.b.c=value`` overrides in place.

    Values are coerced to the existing field's type, so ``--override
    train.lr=1e-4`` keeps ``lr`` a float and ``--override
    model.tap_fractions=0.3,0.6,1.0`` rebuilds a tuple.
    """
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.split(".")
        target: Any = cfg
        for p in parts[:-1]:
            if not hasattr(target, p):
                raise AttributeError(f"no config path {key!r} (at {p!r})")
            target = getattr(target, p)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise AttributeError(f"no config path {key!r} (at {leaf!r})")
        current = getattr(target, leaf)
        setattr(target, leaf, _coerce_value(current, raw))
    return cfg


def add_config_args(parser) -> None:
    """Register the standard ``--config``/``--override`` flags on an argparse."""
    parser.add_argument(
        "--config",
        default="configs.base",
        help="dotted module path (configs.foo) or .py file",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted-path override, repeatable",
    )


def build_config(argv: list[str] | None = None) -> Config:
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    add_config_args(parser)
    args, _ = parser.parse_known_args(argv)
    cfg = load_config(args.config)
    return apply_overrides(cfg, args.override)
