"""Training and evaluation engine.

Single file on purpose: the loop is short enough to read end to end, and the
parts that matter for reproducing a comparison (AMP policy, EMA, the exact
metric aggregation) are easier to audit when they sit together.
"""

from __future__ import annotations

import copy
import math
import os
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from . import MIF_CHANNELS
from .config import Config
from .losses import build_loss
from .metrics import (
    cell_f1,
    dice_per_channel,
    density_mae,
    slide_spearman,
    stratified_mean,
    window_pearson,
)
from .utils import (
    AverageMeter,
    count_parameters,
    get_logger,
    humanize,
    is_main_process,
    log_main,
    prune_checkpoints,
    reduce_mean,
    save_checkpoint,
    seed_everything,
    unwrap,
    write_json,
)

logger = get_logger()


def _nanmean(a: np.ndarray, axis: int = 0) -> np.ndarray:
    """nanmean that returns NaN (not a warning) for an all-NaN slice."""
    a = np.asarray(a, dtype=np.float64)
    finite = np.isfinite(a)
    cnt = finite.sum(axis=axis)
    total = np.where(finite, a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan)


# --------------------------------------------------------------------------- #
# Optimizer / schedule
# --------------------------------------------------------------------------- #


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """AdamW with a separate (smaller) LR for a frozen-then-unfrozen encoder."""
    t = cfg.train
    encoder_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            encoder_params.append(p)
        else:
            other_params.append(p)
    groups = [{"params": other_params, "lr": t.lr}]
    if encoder_params:
        groups.append(
            {"params": encoder_params, "lr": t.lr * t.encoder_lr_scale}
        )
    return torch.optim.AdamW(
        groups, lr=t.lr, weight_decay=t.weight_decay, betas=tuple(t.betas)
    )


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config, steps_per_epoch: int):
    t = cfg.train
    total = max(1, t.epochs * steps_per_epoch)
    warmup = max(1, int(t.warmup_epochs * steps_per_epoch))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if t.scheduler != "cosine":
            return 1.0
        prog = (step - warmup) / max(1, total - warmup)
        prog = min(1.0, max(0.0, prog))
        return t.min_lr_ratio + (1 - t.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Exponential moving average of weights; usually worth a point of Dice on
    small, noisy medical datasets."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(unwrap(model))
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.shadow.eval()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        src = unwrap(model).state_dict()
        dst = self.shadow.state_dict()
        for k, v in src.items():
            if v.dtype.is_floating_point:
                dst[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                dst[k].copy_(v)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        self.shadow.load_state_dict(sd)

    def to(self, device: torch.device) -> "ModelEMA":
        self.shadow.to(device)
        return self


# --------------------------------------------------------------------------- #
# Metric accumulator
# --------------------------------------------------------------------------- #


class MetricAccumulator:
    """Collects per-channel arrays across batches, then aggregates once.

    Aggregating at the end (rather than averaging per-batch numbers) matters for
    the Spearman metrics, which are rank correlations over patches and are not
    linear in the batch mean.
    """

    def __init__(self, threshold: float, window: int, skip_blank: bool) -> None:
        self.threshold = threshold
        self.window = window
        self.skip_blank = skip_blank
        self.dice: list[np.ndarray] = []
        self.pearson: list[np.ndarray] = []
        self.density_mae: list[np.ndarray] = []
        self.pred_density: list[np.ndarray] = []
        self.gt_density: list[np.ndarray] = []
        self.cell: list[dict[str, float]] = []
        self.n = 0

    def update(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        compute_cell: bool = False,
        min_cell_pixels: int = 10,
    ) -> None:
        probs = torch.sigmoid(logits.float())
        self.dice.append(dice_per_channel(probs, target, self.threshold))
        self.pearson.append(
            window_pearson(
                probs, target, self.window, self.threshold, self.skip_blank
            )
        )
        self.density_mae.append(density_mae(probs, target, self.threshold))
        self.pred_density.append(
            (probs > self.threshold).float().mean(dim=(2, 3)).cpu().numpy()
        )
        self.gt_density.append(
            (target > 0.5).float().mean(dim=(2, 3)).cpu().numpy()
        )
        if compute_cell:
            self.cell.append(
                cell_f1(probs, target, self.threshold, min_pixels=min_cell_pixels)
            )
        self.n += 1

    def compute(self, channel_names: list[str] | None = None) -> dict[str, Any]:
        # Infer the channel count from the data rather than assuming 21: the
        # demo config trains on 4 and a truncated channel list would silently
        # mislabel every per-channel entry.
        n_ch = self.gt_density[0].shape[1] if self.gt_density else 0
        if channel_names is None:
            channel_names = list(MIF_CHANNELS[:n_ch]) if n_ch <= len(MIF_CHANNELS) else [
                f"ch{i}" for i in range(n_ch)
            ]
        if len(channel_names) < n_ch:
            channel_names = list(channel_names) + [
                f"ch{i}" for i in range(len(channel_names), n_ch)
            ]
        names = list(channel_names)[:n_ch]
        out: dict[str, Any] = {}

        dice = np.concatenate(self.dice, axis=0).reshape(-1, n_ch)
        pearson = np.concatenate(self.pearson, axis=0).reshape(-1, n_ch)
        dmae = np.concatenate(self.density_mae, axis=0).reshape(-1, n_ch)
        pred_d = np.concatenate(self.pred_density, axis=0)
        gt_d = np.concatenate(self.gt_density, axis=0)

        dice_mean_ch = _nanmean(dice, axis=0)
        pearson_mean_ch = _nanmean(pearson, axis=0)
        dmae_mean_ch = _nanmean(dmae, axis=0)
        spear_ch = slide_spearman(pred_d, gt_d)

        out["dice_per_channel"] = {
            n: float(v) for n, v in zip(names, dice_mean_ch)
        }
        out["pearson_per_channel"] = {
            n: float(v) for n, v in zip(names, pearson_mean_ch)
        }
        out["density_mae_per_channel"] = {
            n: float(v) for n, v in zip(names, dmae_mean_ch)
        }
        out["density_spearman_per_channel"] = {
            n: float(v) for n, v in zip(names, spear_ch)
        }
        out["density_bias_per_channel"] = {
            n: float(p - g)
            for n, p, g in zip(names, pred_d.mean(0), gt_d.mean(0))
        }

        for key, arr in (
            ("dice", dice_mean_ch),
            ("pearson", pearson_mean_ch),
            ("density_mae", dmae_mean_ch),
            ("density_spearman", spear_ch),
        ):
            stats = stratified_mean(arr, names)
            for k, v in stats.items():
                out[f"{key}_{k}"] = v

        if self.cell:
            for k in ("cell_precision", "cell_recall", "cell_f1"):
                vals = [c[k] for c in self.cell]
                vals = [v for v in vals if np.isfinite(v)]
                out[k] = float(np.mean(vals)) if vals else float("nan")

        # Single scalar to select checkpoints on. Dice alone is a poor criterion
        # here: it ignores density bias, which is what downstream statistics
        # consume. Average Dice and density Spearman, over whichever of the two
        # is finite -- an all-NaN channel set yields -1 rather than a silent 0.
        parts = [out["dice_mean"], out["density_spearman_mean"]]
        finite = [v for v in parts if np.isfinite(v)]
        out["score"] = float(np.mean(finite)) if finite else -1.0
        out["n_batches"] = self.n
        return out


# --------------------------------------------------------------------------- #
# Train / eval steps
# --------------------------------------------------------------------------- #


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    loss_fn: nn.Module,
    device: torch.device,
    cfg: Config,
    epoch: int,
    ema: ModelEMA | None = None,
    scaler: torch.amp.GradScaler | None = None,
    adapter: Any | None = None,
) -> dict[str, float]:
    model.train()
    meter = AverageMeter()
    t = cfg.train
    amp_dtype = torch.bfloat16 if t.amp == "bf16" else torch.float16
    use_amp = t.amp in ("bf16", "fp16") and device.type == "cuda"

    n_steps = len(loader)
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()

    for step, (he, mif) in enumerate(loader):
        he = he.to(device, non_blocking=True)
        mif = mif.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            if adapter is not None:
                loss = adapter.train_step(model, he, mif)
            else:
                logits = model(he)
                loss = loss_fn(logits, mif)

        if scaler is not None:
            scaler.scale(loss / t.accum_steps).backward()
        else:
            (loss / t.accum_steps).backward()

        if (step + 1) % t.accum_steps == 0:
            if t.grad_clip > 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], t.grad_clip
                )
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        meter.update("loss", loss.detach().item())
        if step % t.log_every == 0 and is_main_process():
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                "epoch %d  step %d/%d  loss %.4f  lr %.2e  %.1fs",
                epoch, step, n_steps, meter.mean("loss"), lr, time.time() - t0,
            )

    out = {"loss": meter.mean("loss")}
    if hasattr(loss_fn, "components"):
        # A final batch pass just to report the loss decomposition.
        pass
    return out


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
    device: torch.device,
    compute_cell: bool | None = None,
    channel_names: list[str] | None = None,
    adapter: Any | None = None,
) -> dict[str, Any]:
    model.eval()
    acc = MetricAccumulator(
        threshold=cfg.eval.threshold,
        window=cfg.eval.window,
        skip_blank=cfg.eval.skip_blank_windows,
    )
    amp_dtype = torch.bfloat16 if cfg.train.amp == "bf16" else torch.float16
    use_amp = cfg.train.amp in ("bf16", "fp16") and device.type == "cuda"
    do_cell = cfg.eval.compute_cell_f1 if compute_cell is None else compute_cell
    if channel_names is None and cfg.data.channel_names:
        # A dataset with its own panel names its channels in the config, so
        # reports are not labelled with the first N GigaTIME markers.
        channel_names = list(cfg.data.channel_names)

    loss_fn = build_loss(cfg)
    total_loss = 0.0
    n = 0
    for he, mif in loader:
        he = he.to(device, non_blocking=True)
        mif = mif.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            if adapter is not None:
                logits = adapter.predict(model, he)
                loss = torch.zeros((), device=device)
            else:
                logits = model(he)
                loss = loss_fn(logits, mif)
        total_loss += loss.item() * he.shape[0]
        n += he.shape[0]
        acc.update(
            logits, mif, compute_cell=do_cell, min_cell_pixels=cfg.eval.min_cell_pixels
        )

    results = acc.compute(channel_names)
    results["loss"] = total_loss / max(1, n)
    return results


# --------------------------------------------------------------------------- #
# Full fit
# --------------------------------------------------------------------------- #


def fit(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    cfg: Config,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    adapter: Any | None = None,
) -> dict[str, Any]:
    seed_everything(cfg.seed + rank)
    os.makedirs(cfg.output_dir, exist_ok=True)
    cfg.save(os.path.join(cfg.output_dir, "config.json"))

    param_n = count_parameters(model)
    trainable = count_parameters(model, trainable_only=True)
    log_main(
        logger, "model: %s params (%s trainable)",
        humanize(param_n), humanize(trainable),
    )

    optimizer = build_optimizer(model, cfg)
    steps = max(1, len(loaders["train"]))
    scheduler = build_scheduler(optimizer, cfg, steps)

    use_fp16 = cfg.train.amp == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None
    loss_fn = build_loss(cfg)

    ema = None
    if cfg.train.ema:
        ema = ModelEMA(unwrap(model), cfg.train.ema_decay)
        ema.to(device)

    start_epoch = 0
    best = -1.0
    history: list[dict] = []

    resume_path = os.path.join(cfg.output_dir, "last.pt")
    if os.path.exists(resume_path):
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        unwrap(model).load_state_dict(state["model"], strict=False)
        if state.get("optimizer"):
            optimizer.load_state_dict(state["optimizer"])
        start_epoch = state.get("epoch", 0) + 1
        best = state.get("best_metric", -1.0)
        log_main(logger, "resumed from %s at epoch %d", resume_path, start_epoch)

    for epoch in range(start_epoch, cfg.train.epochs):
        if world_size > 1 and hasattr(loaders["train"].sampler, "set_epoch"):
            loaders["train"].sampler.set_epoch(epoch)

        tr = train_one_epoch(
            model, loaders["train"], optimizer, scheduler, loss_fn,
            device, cfg, epoch, ema, scaler, adapter,
        )
        record: dict[str, Any] = {"epoch": epoch, **tr}

        if (epoch + 1) % cfg.train.eval_every_epochs == 0 and "val" in loaders:
            eval_model = ema.shadow if ema is not None else model
            val = evaluate(eval_model, loaders["val"], cfg, device, adapter=adapter)
            record.update({f"val_{k}": v for k, v in val.items() if np.isscalar(v)})
            log_main(
                logger,
                "epoch %d  val dice %.4f  density_spearman %.4f  score %.4f",
                epoch, val["dice_mean"], val["density_spearman_mean"], val["score"],
            )
            if val["score"] > best and is_main_process():
                best = val["score"]
                save_checkpoint(
                    os.path.join(cfg.output_dir, "best.pt"),
                    model, optimizer, epoch, best, cfg, ema,
                )
                write_json(os.path.join(cfg.output_dir, "best_metrics.json"), val)
                log_main(logger, "  new best %.4f -> best.pt", best)

        history.append(record)
        if is_main_process():
            write_json(os.path.join(cfg.output_dir, "history.json"), history)
            save_checkpoint(
                os.path.join(cfg.output_dir, "last.pt"),
                model, optimizer, epoch, best, cfg, ema,
            )
            if (epoch + 1) % cfg.train.save_every_epochs == 0:
                save_checkpoint(
                    os.path.join(cfg.output_dir, f"epoch_{epoch:04d}.pt"),
                    model, optimizer, epoch, best, cfg, ema,
                )
                prune_checkpoints(os.path.join(cfg.output_dir), cfg.train.keep_last)

    if is_main_process() and "test" in loaders:
        state = torch.load(
            os.path.join(cfg.output_dir, "best.pt"), map_location="cpu",
            weights_only=False,
        )
        unwrap(model).load_state_dict(state["model"], strict=False)
        model.to(device)
        test = evaluate(model, loaders["test"], cfg, device, compute_cell=True, adapter=adapter)
        write_json(os.path.join(cfg.output_dir, "test_metrics.json"), test)
        log_main(
            logger,
            "TEST  dice %.4f  pearson %.4f  density_spearman %.4f  density_mae %.5f",
            test["dice_mean"], test["pearson_mean"],
            test["density_spearman_mean"], test.get("density_mae_mean", float("nan")),
        )
        return {"val_best": best, "test": test, "history": history}

    return {"val_best": best, "history": history}
