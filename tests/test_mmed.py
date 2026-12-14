"""Tests. Run with: python -m pytest tests/ -q  (or python tests/run_all.py)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmed import MIF_CHANNELS  # noqa: E402
from mmed.config import (  # noqa: E402
    Config,
    DataConfig,
    ModelConfig,
    apply_overrides,
    load_config,
)
from mmed.data import binarize_mif, otsu_threshold, tissue_fraction  # noqa: E402
from mmed.losses import DiceLoss, build_loss  # noqa: E402
from mmed.metrics import (  # noqa: E402
    cell_f1,
    dice_per_channel,
    slide_spearman,
    stratified_mean,
    window_pearson,
)
from mmed.models import build_model  # noqa: E402
from mmed.models.unet import NestedUNet  # noqa: E402


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def test_config_defaults_are_typed():
    cfg = Config()
    assert isinstance(cfg.data, DataConfig)
    assert isinstance(cfg.model, ModelConfig)
    assert cfg.data.patch_size == 256


def test_config_override_coerces_types():
    cfg = load_config("configs.base")
    apply_overrides(
        cfg,
        ["train.lr=1e-5", "data.batch_size=7", "model.tap_fractions=0.5,1.0"],
    )
    assert cfg.train.lr == 1e-5
    assert isinstance(cfg.train.lr, float)
    assert cfg.data.batch_size == 7
    assert isinstance(cfg.data.batch_size, int)
    assert cfg.model.tap_fractions == (0.5, 1.0)


def test_config_override_rejects_unknown_path():
    cfg = load_config("configs.base")
    with pytest.raises(AttributeError):
        apply_overrides(cfg, ["train.does_not_exist=1"])


def test_config_roundtrip_dict():
    cfg = load_config("configs.smoke")
    again = Config.from_dict(cfg.to_dict())
    assert again.model.encoder == cfg.model.encoder
    assert again.data.patch_size == cfg.data.patch_size


def test_channels_match_reference_order():
    assert len(MIF_CHANNELS) == 21
    assert MIF_CHANNELS[0] == "DAPI"
    assert MIF_CHANNELS[-1] == "Actin"


# --------------------------------------------------------------------------- #
# Data utilities
# --------------------------------------------------------------------------- #


def test_otsu_splits_bimodal_distribution():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.1, 0.02, 5000), rng.normal(0.8, 0.02, 1000)])
    t = otsu_threshold(x)
    assert 0.2 < t < 0.7


def test_otsu_handles_constant_input():
    assert np.isfinite(otsu_threshold(np.zeros(100)))


def test_binarize_preserves_shape_and_values():
    rng = np.random.default_rng(0)
    mif = rng.random((5, 32, 32)).astype(np.float32)
    out = binarize_mif(mif, per_channel=True)
    assert out.shape == mif.shape
    assert set(np.unique(out)).issubset({0.0, 1.0})


def test_tissue_fraction_blank_vs_stained():
    blank = np.full((32, 32, 3), 250, dtype=np.uint8)
    stained = blank.copy()
    stained[:16, :16] = (120, 60, 140)
    assert tissue_fraction(blank) < 0.05
    assert tissue_fraction(stained) > 0.2


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def _tiny_cfg(n_channels: int = 4) -> Config:
    cfg = load_config("configs.smoke")
    cfg.model.num_channels = n_channels
    return cfg


def test_vit_model_output_shape_and_range():
    cfg = _tiny_cfg()
    model = build_model(cfg).eval()
    x = torch.randn(2, 3, cfg.data.patch_size, cfg.data.patch_size)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (
        2, cfg.model.num_channels, cfg.data.patch_size, cfg.data.patch_size
    )
    assert torch.isfinite(out).all()


def test_vit_model_gradients_flow():
    cfg = _tiny_cfg()
    model = build_model(cfg).train()
    x = torch.randn(2, 3, cfg.data.patch_size, cfg.data.patch_size)
    y = (torch.rand(2, cfg.model.num_channels, cfg.data.patch_size,
                    cfg.data.patch_size) > 0.8).float()
    loss = build_loss(cfg)(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads, "no gradients produced"
    assert all(torch.isfinite(g).all() for g in grads)


def test_nested_unet_matches_reference_param_budget():
    model = NestedUNet(3, 21, base_channels=32)
    n = sum(p.numel() for p in model.parameters())
    # The reference reports 9.16M; allow the small difference from using
    # BatchNorm in the VGG blocks.
    assert 8.5e6 < n < 10.0e6, n
    with torch.no_grad():
        out = model(torch.randn(1, 3, 256, 256))
    assert out.shape == (1, 21, 256, 256)


def test_encoder_frozen_means_no_encoder_grads():
    cfg = _tiny_cfg()
    cfg.model.freeze_encoder = True
    model = build_model(cfg)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    assert enc and all(not p.requires_grad for p in enc)


def test_load_config_returns_independent_copies():
    """A mutation on one loaded config must not leak into the next load."""
    a = load_config("configs.smoke")
    a.model.lora_rank = 99
    a.data.batch_size = 12345
    b = load_config("configs.smoke")
    assert b.model.lora_rank != 99
    assert b.data.batch_size != 12345


def test_encoder_none_runs_on_the_conv_stem_alone():
    """`encoder=none` is the default in configs/base.py and an ablation arm."""
    cfg = _tiny_cfg()
    cfg.model.encoder = "none"
    model = build_model(cfg)
    x = torch.randn(2, 3, cfg.data.patch_size, cfg.data.patch_size)
    out = model(x)
    assert out.shape == (2, cfg.model.num_channels, cfg.data.patch_size, cfg.data.patch_size)
    out.mean().backward()


@pytest.mark.parametrize("family", ["vit", "dinov2"])
def test_hf_encoder_frozen_and_lora(tmp_path, family):
    """The `hf:` backend, on a tiny randomly initialized model saved locally.

    This exercises the code path (token layout, layer taps, LoRA targeting) for
    both HF ViT families without network access. It says nothing about any
    particular pretrained checkpoint.
    """
    tf = pytest.importorskip("transformers")
    if family == "vit":
        hf_model = tf.ViTModel(tf.ViTConfig(
            hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
            intermediate_size=128, image_size=64, patch_size=16))
        size = 64
    else:
        hf_model = tf.Dinov2Model(tf.Dinov2Config(
            hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
            mlp_ratio=2, image_size=56, patch_size=14))
        size = 56
    hf_model.save_pretrained(str(tmp_path / family))

    def build(lora_rank):
        cfg = _tiny_cfg()
        cfg.model.encoder = f"hf:{tmp_path / family}"
        cfg.model.encoder_size = size
        cfg.model.freeze_encoder = True
        cfg.model.lora_rank = lora_rank
        return cfg, build_model(cfg)

    def trainable(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    cfg, frozen = build(0)
    out = frozen(torch.randn(2, 3, cfg.data.patch_size, cfg.data.patch_size))
    assert out.shape == (2, cfg.model.num_channels, cfg.data.patch_size, cfg.data.patch_size)
    assert all(
        not p.requires_grad for n, p in frozen.named_parameters() if n.startswith("encoder.")
    )

    _, lora = build(4)
    # LoRA must add trainable parameters inside the otherwise frozen encoder.
    assert trainable(lora) > trainable(frozen)
    lora(torch.randn(2, 3, cfg.data.patch_size, cfg.data.patch_size)).mean().backward()


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #


def test_dice_loss_zero_for_perfect_prediction():
    loss = DiceLoss(smooth=1e-3)
    logits = torch.full((1, 2, 8, 8), 10.0)
    target = torch.ones(1, 2, 8, 8)
    assert loss(logits, target).item() < 1e-3


def test_dice_loss_ignores_all_empty_channels():
    loss = DiceLoss(ignore_empty=True)
    logits = torch.zeros(1, 3, 8, 8)
    target = torch.zeros(1, 3, 8, 8)
    assert loss(logits, target).item() == pytest.approx(0.0, abs=1e-6)


def test_dice_loss_penalises_missed_activation():
    loss = DiceLoss(ignore_empty=True, smooth=1.0)
    empty_pred = torch.full((1, 1, 8, 8), -10.0)
    target = torch.zeros(1, 1, 8, 8)
    target[..., :4, :4] = 1.0
    assert loss(empty_pred, target).item() > 0.5


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_dice_per_channel_perfect():
    p = torch.rand(2, 3, 16, 16)
    t = (p > 0.5).float()
    d = dice_per_channel(p, t, threshold=0.5)
    assert np.allclose(d, 1.0, atol=1e-5)


def test_dice_per_channel_nan_on_empty_target():
    p = torch.zeros(1, 2, 16, 16)
    t = torch.zeros(1, 2, 16, 16)
    d = dice_per_channel(p, t)
    assert np.isnan(d).all()


def test_window_pearson_high_when_counts_match():
    t = torch.zeros(1, 1, 32, 32)
    t[..., 0:8, 0:8] = 1
    t[..., 16:24, 16:24] = 1
    p = t.clone()
    r = window_pearson(p, t, window=8)
    assert r[0] > 0.99


def test_window_pearson_low_when_counts_scrambled():
    t = torch.zeros(1, 1, 32, 32)
    t[..., 0:8, 0:8] = 1
    p = torch.zeros_like(t)
    p[..., 24:32, 24:32] = 0.2
    p[..., 8:16, 8:16] = 0.2
    r = window_pearson(p, t, window=8)
    assert not np.isfinite(r[0]) or r[0] < 0.5


def test_slide_spearman_monotone():
    a = np.arange(10, dtype=float)[:, None]
    b = (a * 3 + 1)
    r = slide_spearman(a, b)
    assert r[0] == pytest.approx(1.0)


def test_cell_f1_perfect_and_empty():
    t = torch.zeros(1, 1, 32, 32)
    t[..., 4:12, 4:12] = 1
    t[..., 20:28, 20:28] = 1
    res = cell_f1(t, t, min_pixels=4)
    assert res["cell_f1"] == pytest.approx(1.0)
    empty = cell_f1(torch.zeros_like(t), t, min_pixels=4)
    assert empty["cell_f1"] == 0.0 or np.isnan(empty["cell_f1"])


def test_stratified_mean_groups_by_localization():
    values = np.ones(21, dtype=float)
    values[0] = 0.5  # DAPI is nuclear
    out = stratified_mean(values, list(MIF_CHANNELS))
    assert out["mean_nuclear"] < out["mean"]
    assert out["mean_surface"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #


def test_smoke_train_loop(tmp_path, monkeypatch):
    """Full fit() on synthetic data: 2 epochs, CPU, tiny model."""
    root = tmp_path / "demo"
    monkeypatch.setenv("MMED_DEMO_DIR", str(root))
    from scripts.make_demo_data import main as make_demo

    sys.argv = [
        "make_demo_data.py",
        "--out", str(root),
        "--patch-size", "64",
        "--channels", "4",
        "--n-train", "16",
        "--n-val", "4",
        "--n-test", "4",
    ]
    make_demo()

    from mmed.data import build_dataloaders
    from mmed.engine import fit

    cfg = load_config("configs.smoke")
    cfg.data.manifest = str(root / "manifest.csv")
    cfg.output_dir = str(tmp_path / "run")
    cfg.train.epochs = 1
    cfg.data.num_workers = 0

    loaders = build_dataloaders(cfg.data)
    assert set(loaders) == {"train", "val", "test"}, set(loaders)

    model = build_model(cfg)
    result = fit(model, loaders, cfg, torch.device("cpu"))
    assert "test" in result
    assert np.isfinite(result["test"]["dice_mean"])
    assert os.path.exists(os.path.join(cfg.output_dir, "test_metrics.json"))


def test_inference_stitch_shapes():
    from mmed.inference import predict_tiles, stitch, tile_image

    img = np.random.randint(0, 255, (100, 130, 3), dtype=np.uint8)
    coords, padded = tile_image(img, patch=32, stride=16)
    assert padded.shape[0] >= 100 and padded.shape[1] >= 130
    preds = np.random.rand(len(coords), 2, 32, 32).astype(np.float32)
    maps = stitch(preds, coords, padded.shape[:2], 32)
    assert maps.shape == (2, padded.shape[0], padded.shape[1])
    assert np.isfinite(maps).all()
    assert (maps >= 0).all() and (maps <= 1).all()
