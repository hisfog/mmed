"""SD2Adapter: marker-wise diffusion training/sampling (Oh et al. scheme).

Two stages (``model.flow_stage``):

    stage 1  DDPM v-prediction, one marker at a time; loss averaged over M
             markers. ``flow_marker_batch=True`` replicates the H&E latent M
             times and runs all markers in one forward (exactly the paper);
             otherwise it loops.
    stage 2  single-step fine-tune: fix t=T, zero noise, decode to pixels and
             use L1/L2 with weight ``flow_ft_lambda`` (frozen VAE, only the
             U-Net updates). Inference becomes a single forward.

Implements ``train_step``/``predict`` so the engine is unchanged.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .flow_adapter import _as01, _logit


def _sd2_alphas_cumprod(T: int, beta_start: float, beta_end: float, device) -> torch.Tensor:
    b0, b1 = math.sqrt(beta_start), math.sqrt(beta_end)
    betas = [(b0 + (b1 - b0) * (t / (T - 1))) ** 2 for t in range(T)]
    p = 1.0
    cum = []
    for b in betas:
        p *= (1.0 - b)
        cum.append(p)
    return torch.tensor(cum, device=device)


class SD2Adapter:
    def __init__(self, cfg, device: torch.device):
        from diffusers import AutoencoderKL

        m = cfg.model
        self.C = m.num_channels
        self.stage = m.flow_stage
        self.marker_batch = m.flow_marker_batch
        self.ft_lambda = m.flow_ft_lambda
        self.steps = max(1, m.flow_sample_steps)
        self.device = device

        self.vae = AutoencoderKL.from_pretrained(m.flow_vae_path).to(device)
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False
        self.scale = self.vae.config.scaling_factor

        self.T = 1000
        self.alphas_bar = _sd2_alphas_cumprod(self.T, 0.00085, 0.012, device)
        self._t_fix = self.T - 1
        self.abar_T = self.alphas_bar[self._t_fix].item()

    @torch.no_grad()
    def _enc(self, x):
        return self.vae.encode(x).latent_dist.mode() * self.scale

    @torch.no_grad()
    def _he_latent(self, he):
        return self._enc(_as01(he))

    @torch.no_grad()
    def _marker_latent(self, mif, m):
        x = mif[:, m][:, None].repeat(1, 3, 1, 1)
        return self._enc(x)

    def _decode(self, z):
        """Frozen-param but differentiable decode (grad flows to the U-Net)."""
        return self.vae.decode(z / self.scale).sample

    # -- engine-facing -------------------------------------------------------
    def train_step(self, model, he, mif):
        return self._train_stage2(model, he, mif) if self.stage == 2 \
            else self._train_stage1(model, he, mif)

    def _train_stage1(self, model, he, mif):
        he_lat = self._he_latent(he)
        if self.marker_batch:
            B = he_lat.shape[0]
            z1 = torch.stack([self._marker_latent(mif, m) for m in range(self.C)], dim=1)
            z1 = z1.reshape(B * self.C, *z1.shape[2:])        # (B*M, 4, h, w)
            he_lat_rep = he_lat.repeat_interleave(self.C, dim=0)
            t = torch.randint(0, self.T, (B * self.C,), device=self.device)
            abar = self.alphas_bar[t].view(-1, 1, 1, 1)
            eps = torch.randn_like(z1)
            zt = abar.sqrt() * z1 + (1 - abar).sqrt() * eps
            v = abar.sqrt() * eps - (1 - abar).sqrt() * z1
            marker = torch.arange(self.C, device=self.device).repeat(B)
            pred = model(zt, he_lat_rep, t, marker=marker)
            return F.mse_loss(pred, v)

        total = 0.0
        for m in range(self.C):
            z1 = self._marker_latent(mif, m)
            b = z1.shape[0]
            t = torch.randint(0, self.T, (b,), device=self.device)
            abar = self.alphas_bar[t].view(b, 1, 1, 1)
            a, c = abar.sqrt(), (1 - abar).sqrt()
            eps = torch.randn_like(z1)
            zt = a * z1 + c * eps
            v = a * eps - c * z1
            pred = model(zt, he_lat, t, marker=torch.full((b,), m, device=self.device))
            total = total + F.mse_loss(pred, v)
        return total / self.C

    def _train_stage2(self, model, he, mif):
        he_lat = self._he_latent(he)
        b = he_lat.shape[0]
        t = torch.full((b,), self._t_fix, device=self.device)
        a = math.sqrt(self.abar_T)
        c = math.sqrt(1.0 - self.abar_T)
        total = 0.0
        for m in range(self.C):
            z0 = self._marker_latent(mif, m)                  # clean latent
            zt = a * z0                                       # ε=0 -> deterministic
            v = model(zt, he_lat, t, marker=torch.full((b,), m, device=self.device))
            z0_hat = a * zt - c * v                           # recover clean
            I_hat = self._decode(z0_hat).clamp(0.0, 1.0).mean(dim=1)  # (b,H,W)
            I_true = mif[:, m].to(self.device)
            l1 = F.l1_loss(I_hat, I_true)
            l2 = F.mse_loss(I_hat, I_true)
            total = total + (1 - self.ft_lambda) * l1 + self.ft_lambda * l2
        return total / self.C

    def predict(self, model, he):
        return self._single_step_predict(model, he) if self.stage == 2 \
            else self._ddim_predict(model, he)

    @torch.no_grad()
    def _ddim_predict(self, model, he):
        he_lat = self._he_latent(he)
        s = self.steps
        ts = torch.linspace(self.T - 1, 0, s, dtype=torch.long, device=self.device)
        chans = []
        for m in range(self.C):
            b = he_lat.shape[0]
            z = torch.randn_like(he_lat)
            for i, ti in enumerate(ts.tolist()):
                t = torch.full((b,), ti, device=self.device)
                v = model(z, he_lat, t, marker=torch.full((b,), m, device=self.device))
                abar = self.alphas_bar[ti]
                a, c = math.sqrt(abar), math.sqrt(1.0 - abar)
                z0 = a * z - c * v
                eps = c * z + a * v
                abar_prev = self.alphas_bar[ts[i + 1]] if i + 1 < len(ts) else 1.0
                z = math.sqrt(abar_prev) * z0 + math.sqrt(1.0 - abar_prev) * eps
            chans.append(self._decode(z).clamp(0.0, 1.0).mean(dim=1))
        p = torch.stack(chans, dim=1)
        return _logit(p)

    @torch.no_grad()
    def _single_step_predict(self, model, he):
        he_lat = self._he_latent(he)
        b = he_lat.shape[0]
        t = torch.full((b,), self._t_fix, device=self.device)
        a = math.sqrt(self.abar_T)
        c = math.sqrt(1.0 - self.abar_T)
        chans = []
        for m in range(self.C):
            zt = torch.zeros_like(he_lat)                     # deterministic input
            v = model(zt, he_lat, t, marker=torch.full((b,), m, device=self.device))
            z0 = a * zt - c * v                                # ≈ -c·v
            chans.append(self._decode(z0).clamp(0.0, 1.0).mean(dim=1))
        p = torch.stack(chans, dim=1)
        return _logit(p)