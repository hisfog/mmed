#!/usr/bin/env python
"""Rectified-flow train/eval loop, driven by a config (orion_flow_{pixel,vae}_19ch).

Pixel mode flows on one of channels/mosaic/rgb_mosaic representations directly.
VAE mode (``model.flow_use_vae=True``) encodes the rgb_mosaic through a frozen
pretrained RGB VAE and flows in latent. End-to-end: velocity-MSE train, Euler
sampling, decode/un-mosaic -> threshold -> per-channel dice, checkpoint+history.

    python scripts/train_flow.py --config configs.orion_flow_pixel_19ch --out runs/x
    python scripts/train_flow.py --config configs.orion_flow_vae_19ch  --out runs/y
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmed.config import apply_overrides, load_config  # noqa: E402
from mmed.data import build_dataloaders  # noqa: E402
from mmed.models import build_model  # noqa: E402
from mmed.targets import from_rgb_mosaic, from_mosaic, repeat_to_grid, to_rgb_mosaic, to_mosaic  # noqa: E402
from mmed.utils import seed_everything  # noqa: E402


def _as01(he: torch.Tensor) -> torch.Tensor:
    return he.float() / 255.0 if he.float().max() > 1.5 else he.float()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--limit-batches", type=int, default=0)
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.override)
    if args.batch:
        cfg.data.batch_size = args.batch
        cfg.data.eval_batch_size = args.batch
    cfg.data.num_workers = 0
    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.lr:
        cfg.train.lr = args.lr
    cfg.output_dir = args.out
    os.makedirs(args.out, exist_ok=True)
    seed_everything(cfg.seed)

    rep = cfg.model.flow_representation
    use_vae = cfg.model.flow_use_vae
    steps = cfg.model.flow_sample_steps
    C = cfg.model.num_channels

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_dataloaders(cfg.data, rank=0, world_size=1, seed=cfg.seed)
    train_loader = loaders["train"]
    val_loader = loaders.get("val")

    model = build_model(cfg).to(device)

    vae = None
    if use_vae:
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(cfg.model.flow_vae_path).to(device)
        vae.eval()
        for p in vae.parameters():
            p.requires_grad = False
        scale = vae.config.scaling_factor

        @torch.no_grad()
        def enc(x):
            return vae.encode(x).latent_dist.mode() * scale

        @torch.no_grad()
        def dec(z):
            return vae.decode(z / scale).sample.clamp(0.0, 1.0)

    print(f"representation={rep}  use_vae={use_vae}  C={C}  steps={steps}  "
          f"params={sum(p.numel() for p in model.parameters()):,}  device={device}",
          flush=True)

    # --- target / condition / decode mapping ---------------------------------
    def rep_target(x):
        x = x.to(device)
        if use_vae:
            return enc(to_rgb_mosaic(x))
        return {"channels": x, "mosaic": to_mosaic(x), "rgb_mosaic": to_rgb_mosaic(x)}[rep]

    def rep_condition(he):
        he = _as01(he.to(device))
        if use_vae:
            return enc(repeat_to_grid(he, math.ceil(C / 3)))
        if rep == "channels":
            return he
        return repeat_to_grid(he, {"mosaic": C, "rgb_mosaic": math.ceil(C / 3)}[rep])

    def to_channels(pred):
        if use_vae:
            return from_rgb_mosaic(dec(pred), C)
        pred = torch.sigmoid(pred)
        return {"channels": pred, "mosaic": from_mosaic(pred, C),
                "rgb_mosaic": from_rgb_mosaic(pred, C)}[rep]

    # --- train ---------------------------------------------------------------
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    history = []
    for epoch in range(cfg.train.epochs):
        model.train()
        tot, nb = 0.0, 0
        for i, (he_b, mif_b) in enumerate(train_loader):
            if args.limit_batches and i >= args.limit_batches:
                break
            x1 = rep_target(mif_b)
            b = x1.shape[0]
            t = torch.rand(b, device=device)
            x0 = torch.randn_like(x1)
            tw = t.view(b, *([1] * (x1.dim() - 1)))
            xt = (1 - tw) * x0 + tw * x1
            v = x1 - x0
            pred = model(xt, rep_condition(he_b), t)
            loss = F.mse_loss(pred, v)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        avg = tot / max(nb, 1)
        print(f"epoch {epoch}  train_loss {avg:.4f}", flush=True)

        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                he_b, mif_b = next(iter(val_loader))
                pred = model.euler_sample(rep_condition(he_b), steps=steps)
                pred_tgt = to_channels(pred)
                pt = (pred_tgt > 0.5).float()
                gt = (mif_b.to(device) > 0.5).float()
                inter = (pt * gt).sum((0, 2, 3))
                dice = (2 * inter) / (pt.sum((0, 2, 3)) + gt.sum((0, 2, 3)) + 1e-6)
                d_mean = dice.mean().item()
                print(f"epoch {epoch}  val_dice_mean {d_mean:.4f}", flush=True)
            history.append({"epoch": epoch, "train_loss": avg, "val_dice_mean": d_mean,
                            "val_dice_per_channel": dice.tolist()})
        else:
            history.append({"epoch": epoch, "train_loss": avg})

    torch.save({"model": model.state_dict(), "history": history},
               os.path.join(args.out, "last.pt"))
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"done -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())