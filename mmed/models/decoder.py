"""Dense decoder: multi-scale fusion of ViT tokens + a native-resolution stem.

Why this shape
--------------
A patch-14 ViT fed a 224 crop produces a 16x16 token grid. The target is a
256x256 map of per-pixel protein activation, where an individual nucleus is
about 10 pixels. No amount of decoder cleverness invents that detail from 16x16
tokens, so the design has two inputs:

* the ViT branch, carrying *what* is in the patch (semantics, cell states)
* the conv stem, carrying *where* the edges and textures are (detail)

They are fused at 1/4 resolution and upsampled once. This is the same argument
that makes DPT work for depth, with the extra branch because pathology targets
are far sparser than depth maps.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=min(32, max(1, c // 8)), num_channels=c)


class ConvBlock(nn.Module):
    """3x3 conv -> GroupNorm -> SiLU, with a residual when shapes allow."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm = _gn(cout)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = _gn(cout)
        self.skip = (
            nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class HRStem(nn.Module):
    """Native-resolution conv stem producing features at 1/2, 1/4, 1/8.

    Deliberately tiny: it is a detail extractor, not a second encoder. Its
    whole job is to hand the decoder high-frequency structure that the ViT
    cannot represent at patch-14 granularity.
    """

    def __init__(self, in_channels: int = 3, channels: Sequence[int] = (32, 64, 128)):
        super().__init__()
        c0, c1, c2 = channels
        self.s2 = nn.Sequential(
            nn.Conv2d(in_channels, c0, 3, stride=2, padding=1, bias=False),
            _gn(c0),
            nn.SiLU(inplace=True),
            nn.Conv2d(c0, c0, 3, padding=1, bias=False),
            _gn(c0),
            nn.SiLU(inplace=True),
        )
        self.s4 = nn.Sequential(
            nn.Conv2d(c0, c1, 3, stride=2, padding=1, bias=False),
            _gn(c1),
            nn.SiLU(inplace=True),
        )
        self.s8 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
            _gn(c2),
            nn.SiLU(inplace=True),
        )
        self.out_channels = (c0, c1, c2)

    def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        f2 = self.s2(x)
        f4 = self.s4(f2)
        f8 = self.s8(f4)
        return {2: f2, 4: f4, 8: f8}


class Reassemble(nn.Module):
    """1x1 projection of a token map, resized to a target stride."""

    def __init__(self, embed_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(embed_dim, out_dim, 1)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(
            self.proj(x), size=size, mode="bilinear", align_corners=False
        )


class DenseDecoder(nn.Module):
    """ViT taps + HR stem -> C-channel logits at native resolution."""

    def __init__(
        self,
        embed_dim: int,
        num_taps: int,
        dec_dim: int,
        num_channels: int,
        native_size: int,
        token_grid: int,
        use_hr_stem: bool = True,
        hr_channels: Sequence[int] = (32, 64, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.native_size = native_size
        self.use_hr_stem = use_hr_stem
        self.num_taps = num_taps
        if num_taps == 0 and not use_hr_stem:
            raise ValueError("decoder needs ViT taps, an HR stem, or both")

        # Token-grid fusion.
        self.token_fuse: nn.Module
        if num_taps > 0:
            self.reassemble = nn.ModuleList(
                [Reassemble(embed_dim, dec_dim) for _ in range(num_taps)]
            )
            self.token_fuse = ConvBlock(dec_dim * num_taps, dec_dim)
        else:
            self.reassemble = nn.ModuleList([])
            self.token_fuse = nn.Identity()

        self.stem = HRStem(3, hr_channels) if self.use_hr_stem else None

        # Stage 4 (/4) receives tokens + stem/4; stage 2 (/2) and 1 receive the
        # stem at increasing resolution so the final upsample is only 2x. With
        # no encoder (num_taps == 0) the stem features are the only input.
        fuse_in = (dec_dim if num_taps > 0 else 0) + (
            hr_channels[1] if self.use_hr_stem else 0
        )
        self.stage4 = ConvBlock(fuse_in, dec_dim)
        if self.use_hr_stem:
            self.stage2 = ConvBlock(dec_dim + hr_channels[0], dec_dim // 2)
            self.stage1 = ConvBlock(dec_dim // 2, dec_dim // 4)
        else:
            self.stage2 = ConvBlock(dec_dim, dec_dim // 2)
            self.stage1 = ConvBlock(dec_dim // 2, dec_dim // 4)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Conv2d(dec_dim // 4, num_channels, 1)

    def forward(
        self, features: list[torch.Tensor], native: torch.Tensor
    ) -> torch.Tensor:
        n = self.native_size
        s4 = (n // 4, n // 4)
        stem_feats = self.stem(native) if self.stem is not None else None

        if self.num_taps > 0:
            maps = [self.reassemble[i](f, s4) for i, f in enumerate(features)]
            x = self.token_fuse(torch.cat(maps, dim=1))
            if stem_feats is not None:
                x = torch.cat([x, stem_feats[4]], dim=1)
        else:
            if stem_feats is None:
                raise RuntimeError("decoder needs either ViT taps or an HR stem")
            x = stem_feats[4]

        x = self.stage4(x)                                    # /4
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if stem_feats is not None:
            x = torch.cat([x, stem_feats[2]], dim=1)          # /2
        x = self.stage2(x)
        x = F.interpolate(x, size=(n, n), mode="bilinear", align_corners=False)
        x = self.stage1(x)                                    # /1
        return self.head(self.dropout(x))
