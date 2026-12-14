"""SDXL-structure marker-wise U-Net (pretrained SDXL UNet, fp16).

Same marker-wise diffusion scheme as ``MarkerWiseSD2UNet``, but on SDXL's
pretrained UNet2DConditionModel. Conditioning mapping (closest yet to Oh et al.):

    * H&E -> SD VAE latent (4ch) + noisy marker latent (4ch) concat -> conv_in 4->8
    * marker one-hot -> ``text_embeds`` (pooled text slot) -> added to the time
      embedding (SDXL's ``addition_embed_type="text_time"``) — i.e. the marker is
      injected *into the timestep embedding*, exactly like the paper
    * cross-attention gets a learned null token (H&E already lives in the input)
    * ``time_ids`` (resolution conditioning) is a learned constant

``small=True`` builds a shrunken text_time UNet for CPU smoke; otherwise the
pretrained SDXL UNet is loaded from ``unet_path``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel

_SMALL_SDXL_CONFIG = dict(
    sample_size=64, in_channels=4, out_channels=4,
    down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
                      "CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"),
    block_out_channels=(32, 64, 128, 128),
    layers_per_block=1,
    cross_attention_dim=64,
    attention_head_dim=(2, 4, 8, 8),
    norm_num_groups=32,
    addition_embed_type="text_time",
    addition_time_embed_dim=16,
    projection_class_embeddings_input_dim=160,
)


class MarkerWiseSDXLUNet(nn.Module):
    flow = True
    marker_wise = True

    def __init__(self, num_markers: int, unet_path: str = "", small: bool = False):
        super().__init__()
        if small:
            self.unet = UNet2DConditionModel(**_SMALL_SDXL_CONFIG)
        else:
            self.unet = UNet2DConditionModel.from_pretrained(
                unet_path, subfolder="unet", variant="fp16", torch_dtype=torch.bfloat16
            )

        self.cross_attention_dim = self.unet.config.cross_attention_dim
        self.addition_time_embed_dim = self.unet.config.addition_time_embed_dim
        # text_embeds dim = projection input - 6 * addition_time_embed_dim
        self.text_embeds_dim = (
            self.unet.config.projection_class_embeddings_input_dim
            - 6 * self.addition_time_embed_dim
        )
        self.num_markers = num_markers

        # conv_in 4 -> 8 (concat [H&E latent, marker latent])
        old = self.unet.conv_in
        new = nn.Conv2d(8, old.out_channels, old.kernel_size, old.stride, old.padding)
        with torch.no_grad():
            new.weight.data.zero_()
            new.weight.data[:, :4] = old.weight * 0.5
            new.weight.data[:, 4:] = old.weight * 0.5
            if old.bias is not None:
                new.bias.data.copy_(old.bias)
        self.unet.conv_in = new

        # marker -> pooled-text slot (added to the time embedding)
        self.marker_emb = nn.Embedding(num_markers, self.text_embeds_dim)
        # null cross-attn token (H&E is already in the concat input)
        self.null_enc = nn.Parameter(torch.randn(1, 1, self.cross_attention_dim) * 0.02)
        # resolution/time_ids conditioning, learned
        self.time_ids = nn.Parameter(torch.zeros(1, 6))

        # bf16 + gradient checkpointing: fixed-precision (no fp16 overflow -> NaN)
        # and reduced activation memory for the 19-marker stage-2 decode loop.
        self.unet.enable_gradient_checkpointing()
        self.to(self.unet.dtype)  # align conv_in / marker_emb / null_enc / time_ids

    def forward(self, z_t, he_latent, t, marker):
        b = z_t.shape[0]
        sample = torch.cat([he_latent, z_t], dim=1)          # (B, 8, h, w)
        te = self.marker_emb(marker)                          # (B, text_embeds_dim)
        enc = self.null_enc.expand(b, -1, -1)                 # (B, 1, cad)
        added = {"text_embeds": te, "time_ids": self.time_ids.expand(b, -1)}
        return self.unet(
            sample=sample, timestep=t,
            encoder_hidden_states=enc, added_cond_kwargs=added,
        ).sample