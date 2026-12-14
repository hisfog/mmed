"""SD2-structure U-Net (diffusers ``UNet2DConditionModel``) with marker-wise
conditioning — the Oh et al. (AAAI 2026) scheme, random-initialized.

The backbone is SD2's U-Net *architecture*, random-initialized by default or
loaded from pretrained SD2 weights via ``sd2_path``. Conditioning follows the
paper:

    * a single marker at a time (not the whole 19ch montage)
    * H&E -> SD VAE latent (4ch), marker -> replicate x3 -> SD VAE latent (4ch),
      concatenated channel-wise -> conv_in is 4->8 (weights duplicated, halved)
    * marker id -> learnable embedding -> fed as cross-attention tokens
      (functionally equivalent to the paper's one-hot-in-timestep-embedding)
    * v-prediction (SD2's native objective)

``small=True`` shrinks the block channel count so the marker-wise loop can be
smoke-tested on CPU; the real config uses the full SD2 layout (865M).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel

SD2_UNET_CONFIG = dict(
    sample_size=64,
    in_channels=4,
    out_channels=4,
    down_block_types=(
        "CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D", "DownBlock2D",
    ),
    up_block_types=(
        "UpBlock2D", "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
    ),
    block_out_channels=(320, 640, 1280, 1280),
    layers_per_block=2,
    cross_attention_dim=1024,
    attention_head_dim=(5, 10, 20, 20),
    norm_num_groups=32,
)

_SMALL_UNET_CONFIG = dict(
    sample_size=64,
    in_channels=4,
    out_channels=4,
    down_block_types=(
        "CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D", "DownBlock2D",
    ),
    up_block_types=(
        "UpBlock2D", "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
    ),
    block_out_channels=(32, 64, 128, 128),
    layers_per_block=1,
    cross_attention_dim=64,
    attention_head_dim=(2, 4, 8, 8),
    norm_num_groups=32,
)


class MarkerWiseSD2UNet(nn.Module):
    flow = True
    marker_wise = True

    def __init__(self, num_markers: int, small: bool = False, sd2_path: str = ""):
        super().__init__()
        if small:
            self.unet = UNet2DConditionModel(**_SMALL_UNET_CONFIG)
        elif sd2_path:
            self.unet = UNet2DConditionModel.from_pretrained(sd2_path, subfolder="unet")
        else:
            self.unet = UNet2DConditionModel(**SD2_UNET_CONFIG)
        self.cross_attention_dim = self.unet.config.cross_attention_dim
        self.num_markers = num_markers

        # conv_in 4 -> 8: concat [H&E latent(4), noisy marker latent(4)];
        # initialize by duplicating the original 4ch weights and halving.
        old = self.unet.conv_in
        new = nn.Conv2d(8, old.out_channels, old.kernel_size, old.stride, old.padding)
        with torch.no_grad():
            new.weight.data.zero_()
            new.weight.data[:, :4] = old.weight * 0.5
            new.weight.data[:, 4:] = old.weight * 0.5
            if old.bias is not None:
                new.bias.data.copy_(old.bias)
        self.unet.conv_in = new

        self.marker_emb = nn.Embedding(num_markers, self.cross_attention_dim)

    def forward(self, z_t, he_latent, t, marker):
        sample = torch.cat([he_latent, z_t], dim=1)  # (B, 8, h, w)
        enc = self.marker_emb(marker)[:, None]        # (B, 1, cross_attention_dim)
        return self.unet(sample=sample, timestep=t, encoder_hidden_states=enc).sample