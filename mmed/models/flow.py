"""Rectified-flow U-Net for H&E -> multi-channel virtual mIF (scratch, no VAE).

The 19 target channels are treated as a single (19, H, W) tensor; H&E (3, H, W)
is concatenated to the noised latent x_t, so the network input is 22 channels.
No pretrained VAE — the flow runs directly in pixel space, which sidesteps the
"multi-channel doesn't fit a 3-ch RGB VAE" problem entirely.

    x_t = (1-t) x_0 + t x_1        x_0 ~ N(0,I), x_1 = target in [0,1]
    v   = x_1 - x_0                (rectified-flow velocity)
    network  v_theta(x_t, he, t)
    loss     MSE(v_theta, v)
    sample   Euler ODE, 1..N steps

``base``/``levels`` are deliberately small for mock runs; raise them for the
real baseline.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t.to(torch.float32)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class _ResBlock(nn.Module):
    """Conv(3x3) -> GroupNorm -> FiLM(t) -> SiLU -> Conv(3x3), with time mod."""

    def __init__(self, ch: int, out_ch: int, t_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, ch), ch)
        self.conv1 = nn.Conv2d(ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.t_scale = nn.Linear(t_dim, out_ch)
        self.t_shift = nn.Linear(t_dim, out_ch)
        self.res = nn.Conv2d(ch, out_ch, 1) if ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        s = self.t_scale(t)[:, :, None, None]
        b = self.t_shift(t)[:, :, None, None]
        h = self.norm2(h) * (1 + s) + b
        h = self.act(h)
        h = self.conv2(h)
        return h + self.res(x)


class RectifiedFlowUNet(nn.Module):
    flow = True  # lets the engine/loader branch on generative mode

    def __init__(self, num_channels: int = 19, base: int = 32, levels: int = 3,
                 t_dim: int = 64, cond_channels: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.levels = levels
        self.t_dim = t_dim
        self.cond_channels = cond_channels
        ch = lambda i: base * (2 ** min(i, levels - 1))

        self.in_conv = nn.Conv2d(num_channels + cond_channels, base, 3, padding=1)
        self.enc, self.downs = nn.ModuleList(), nn.ModuleList()
        c = base
        for i in range(levels):
            self.enc.append(_ResBlock(c, ch(i), t_dim))
            self.downs.append(nn.Conv2d(ch(i), ch(i), 4, stride=2, padding=1))
            c = ch(i)
        self.mid = _ResBlock(c, c, t_dim)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(levels)):
            self.up.append(nn.ConvTranspose2d(c, ch(i), 4, stride=2, padding=1))
            self.dec.append(_ResBlock(ch(i) + ch(i), ch(i), t_dim))
            c = ch(i)
        self.out_conv = nn.Conv2d(base, num_channels, 3, padding=1)

    def _feat(self, x_t: torch.Tensor, he: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = timestep_embedding(t, self.t_dim)
        x = self.in_conv(torch.cat([x_t, he], dim=1))
        skips = []
        for i in range(self.levels):
            x = self.enc[i](x, te)
            skips.append(x)
            x = self.downs[i](x)
        x = self.mid(x, te)
        for i in range(self.levels):
            x = self.up[i](x)
            x = torch.cat([x, skips[self.levels - 1 - i]], dim=1)
            x = self.dec[i](x, te)
        return self.out_conv(x)

    def forward(self, x_t: torch.Tensor, he: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict the rectified-flow velocity v (same shape as x_t)."""
        return self._feat(x_t, he, t)

    @torch.no_grad()
    def euler_sample(self, cond: torch.Tensor, steps: int = 1) -> torch.Tensor:
        """Euler-ODE sampling x_0=noise -> x_1, deterministic given ``cond``.

        Rectified flow: dx/dt = v(x_t, t) with v = x_1 - x_0 constant along the
        straight path, so 1 step is exact when v is perfectly predicted.
        Returns the raw velocity-integrated x (caller maps it to the output
        domain: sigmoid for pixel [0,1], or a VAE decode for latent flow).
        """
        b = cond.shape[0]
        device = cond.device
        x = torch.randn(b, self.num_channels, cond.shape[-2], cond.shape[-1], device=device)
        dt = 1.0 / max(steps, 1)
        for i in range(steps):
            t = torch.full((b,), i * dt, device=device)
            v = self._feat(x, cond, t)
            x = x + dt * v
        return x


# --------------------------------------------------------------------------- #
# DiT backbone (Diffusion Transformer, Peebles & Xie 2022)                     #
# --------------------------------------------------------------------------- #


def _patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H // p) * (W // p), C * p * p)


def _unpatchify(x: torch.Tensor, p: int, C: int, H: int, W: int) -> torch.Tensor:
    B = x.shape[0]
    x = x.reshape(B, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C, H, W)


def _sinusoidal_1d(seq: int, dim: int, device, base: float = 10000.0) -> torch.Tensor:
    pos = torch.arange(seq, device=device).float()[:, None]
    i = torch.arange(dim // 2, device=device).float()[None]
    ang = pos / (base ** (2 * i / dim))
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim)
        )

    def forward(self, x):
        return self.net(x)


class _DiTBlock(nn.Module):
    """Transformer block with adaLN-Zero time modulation (Peebles & Xie)."""

    def __init__(self, dim: int, heads: int, t_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, 6 * dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s1, b1, s2, b2, g1, g2 = self.adaLN(t).chunk(6, dim=-1)
        n = self.norm1(x) * (1 + s1[:, None, :]) + b1[:, None, :]
        a, _ = self.attn(n, n, n, need_weights=False)
        x = x + g1[:, None, :] * a
        n = self.norm2(x) * (1 + s2[:, None, :]) + b2[:, None, :]
        x = x + g2[:, None, :] * self.mlp(n)
        return x


class RectifiedFlowDiT(nn.Module):
    """Rectified-flow Diffusion Transformer (in-context conditioning).

    Patchifies x_t and the H&E condition, concatenates the token sequences,
    runs adaLN-Zero transformer blocks, then depatchifies the x_t tokens back
    to the flow velocity. Most natural in latent space (small spatial grid);
    for pixel flow, use a larger ``patch``.
    """

    flow = True

    def __init__(self, num_channels: int = 4, cond_channels: int = 4,
                 patch: int = 2, hidden: int = 384, depth: int = 6, heads: int = 6,
                 t_dim: int = 64):
        super().__init__()
        self.num_channels = num_channels
        self.cond_channels = cond_channels
        self.patch = patch
        self.hidden = hidden
        self.x_in = num_channels * patch * patch
        self.c_in = cond_channels * patch * patch
        self.x_proj = nn.Linear(self.x_in, hidden)
        self.c_proj = nn.Linear(self.c_in, hidden)
        self.blocks = nn.ModuleList(
            [_DiTBlock(hidden, heads, t_dim) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.head = nn.Linear(hidden, self.x_in)

    def _joint(self, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x_t.shape
        p = self.patch
        x = self.x_proj(_patchify(x_t, p))           # (B, Nx, hidden)
        c = self.c_proj(_patchify(cond, p))          # (B, Nc, hidden)
        seq = torch.cat([x, c], dim=1)               # (B, Nx+Nc, hidden)
        seq = seq + _sinusoidal_1d(seq.shape[1], self.hidden, seq.device)[None]
        te = timestep_embedding(t, self.blocks[0].adaLN[1].in_features)
        for blk in self.blocks:
            seq = blk(seq, te)
        x = self.final_norm(seq[:, : x.shape[1]])
        return _unpatchify(self.head(x), p, self.num_channels, H, W)

    def forward(self, x_t, cond, t):
        return self._joint(x_t, cond, t)

    @torch.no_grad()
    def euler_sample(self, cond: torch.Tensor, steps: int = 1) -> torch.Tensor:
        b = cond.shape[0]
        device = cond.device
        x = torch.randn(b, self.num_channels, cond.shape[-2], cond.shape[-1], device=device)
        dt = 1.0 / max(steps, 1)
        for i in range(steps):
            t = torch.full((b,), i * dt, device=device)
            v = self._joint(x, cond, t)
            x = x + dt * v
        return x


class DiTFlow(nn.Module):
    """Pretrained DiT (e.g. ``facebook/DiT-XL-2-256``) as a rectified-flow backbone.

    In-context conditioning: the noised target latent and the H&E latent are
    patchified with the *same* pretrained ``PatchEmbed``, concatenated along the
    token axis, run through the pretrained adaLN-Zero transformer, and only the
    target tokens are unpatchified back to the flow velocity. Designed for
    ``flow_use_vae=True`` (4-channel latent); DiT-XL/2's ``sample_size=32``
    matches a 256px input (32x32 latent -> 16x16 tokens), so no pos-embed
    interpolation is needed.
    """

    flow = True

    def __init__(self, transformer: nn.Module):
        super().__init__()
        self.transformer = transformer
        self.patch_size = transformer.config.patch_size
        self.in_channels = transformer.config.in_channels
        self.out_channels = transformer.config.out_channels
        # DiT reserves the last class index as the null/unconditional class.
        self.null_class = int(
            transformer.transformer_blocks[0].norm1.emb.class_embedder.num_classes
        )

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.transformer.pos_embed(x)

    def forward(self, z_t: torch.Tensor, he_latent: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        H, W = z_t.shape[-2], z_t.shape[-1]
        p = self.patch_size
        nh, nw = H // p, W // p
        n_tok = nh * nw
        cls = torch.full((z_t.shape[0],), self.null_class, dtype=torch.long, device=z_t.device)
        seq = torch.cat([self._tokens(z_t), self._tokens(he_latent)], dim=1)  # (B, 2N, d)
        for blk in self.transformer.transformer_blocks:
            seq = blk(
                seq,
                attention_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                timestep=t,
                cross_attention_kwargs=None,
                class_labels=cls,
            )
        x = seq[:, :n_tok]  # target tokens only
        cond = self.transformer.transformer_blocks[0].norm1.emb(t, cls, hidden_dtype=x.dtype)
        shift, scale = self.transformer.proj_out_1(F.silu(cond)).chunk(2, dim=1)
        x = self.transformer.norm_out(x) * (1 + scale[:, None]) + shift[:, None]
        x = self.transformer.proj_out_2(x)  # (B, N, out * p^2)
        x = x.reshape(-1, nh, nw, p, p, self.out_channels)
        x = torch.einsum("nhwpqc->nchpwq", x)
        x = x.reshape(-1, self.out_channels, H, W)
        return x[:, : self.in_channels]  # velocity channels

    @torch.no_grad()
    def euler_sample(self, cond: torch.Tensor, steps: int = 1) -> torch.Tensor:
        b = cond.shape[0]
        x = torch.randn(b, self.in_channels, cond.shape[-2], cond.shape[-1], device=cond.device)
        dt = 1.0 / max(steps, 1)
        for i in range(steps):
            t = torch.full((b,), i * dt, device=cond.device)
            x = x + dt * self.forward(x, cond, t)
        return x