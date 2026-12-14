"""FlowAdapter: bundles the generative-model specifics (target representation,
optional VAE, rectified-flow step, sampling) so the train/eval engine can branch
cleanly on ``model.flow`` instead of knowing pixel-vs-latent-vs-mosaic details.

The engine treats every model uniformly:

    deterministic  logits = model(he)          loss = dice+BCE(logits, mif)
    generative     logits = adapter.predict()  loss = velocity MSE (adapter.step)

``adapter.predict`` returns *logits* (post-logit-transformed probabilities) so
the existing ``MetricAccumulator`` (which applies ``sigmoid`` internally) works
for both backbones unchanged.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .targets import from_mosaic, from_rgb_mosaic, repeat_to_grid, to_mosaic, to_rgb_mosaic


def _as01(x: torch.Tensor) -> torch.Tensor:
    return x.float() / 255.0 if x.float().max() > 1.5 else x.float()


def _logit(p: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.log(p.clamp(eps, 1 - eps))


class FlowAdapter:
    def __init__(self, cfg, device: torch.device):
        m = cfg.model
        self.rep = m.flow_representation
        self.use_vae = m.flow_use_vae
        self.C = m.num_channels
        self.steps = m.flow_sample_steps
        self.device = device

        self.vae = None
        if self.use_vae:
            from diffusers import AutoencoderKL

            self.vae = AutoencoderKL.from_pretrained(m.flow_vae_path).to(device)
            self.vae.eval()
            for p in self.vae.parameters():
                p.requires_grad = False
            self.scale = self.vae.config.scaling_factor

    @torch.no_grad()
    def _enc(self, x):
        return self.vae.encode(x).latent_dist.mode() * self.scale

    @torch.no_grad()
    def _dec(self, z):
        return self.vae.decode(z / self.scale).sample.clamp(0.0, 1.0)

    # -- target / condition --------------------------------------------------
    def _target(self, mif: torch.Tensor) -> torch.Tensor:
        mif = mif.to(self.device)
        if self.use_vae:
            return self._enc(to_rgb_mosaic(mif))
        return {"channels": mif, "mosaic": to_mosaic(mif),
                "rgb_mosaic": to_rgb_mosaic(mif)}[self.rep]

    def _condition(self, he: torch.Tensor) -> torch.Tensor:
        he = _as01(he.to(self.device))
        if self.use_vae:
            return self._enc(repeat_to_grid(he, math.ceil(self.C / 3)))
        if self.rep == "channels":
            return he
        n_cells = {"mosaic": self.C, "rgb_mosaic": math.ceil(self.C / 3)}[self.rep]
        return repeat_to_grid(he, n_cells)

    def _to_channels(self, raw: torch.Tensor) -> torch.Tensor:
        """raw flow output (velocity-integrated x) -> (C, H, W) probability"""
        if self.use_vae:
            return from_rgb_mosaic(self._dec(raw), self.C)
        raw = torch.sigmoid(raw)
        return {"channels": raw, "mosaic": from_mosaic(raw, self.C),
                "rgb_mosaic": from_rgb_mosaic(raw, self.C)}[self.rep]

    # -- engine-facing -------------------------------------------------------
    def train_step(self, model, he: torch.Tensor, mif: torch.Tensor) -> torch.Tensor:
        x1 = self._target(mif)
        b = x1.shape[0]
        t = torch.rand(b, device=self.device)
        x0 = torch.randn_like(x1)
        tw = t.view(b, *([1] * (x1.dim() - 1)))
        xt = (1 - tw) * x0 + tw * x1
        v = x1 - x0
        pred = model(xt, self._condition(he), t)
        return F.mse_loss(pred, v)

    @torch.no_grad()
    def predict(self, model, he: torch.Tensor) -> torch.Tensor:
        mod = getattr(model, "module", model)  # unwrap DDP
        raw = mod.euler_sample(self._condition(he), steps=self.steps)
        p = self._to_channels(raw)
        return _logit(p)  # logits, so MetricAccumulator's sigmoid recovers p