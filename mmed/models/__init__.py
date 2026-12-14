"""Model package: encoders, dense decoder, baselines, and the assembled model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .decoder import DenseDecoder
from .flow import DiTFlow, RectifiedFlowDiT, RectifiedFlowUNet
from .unet import NestedUNet
from .vit import build_encoder, ViTEncoder


class VirtualMIFTranslator(nn.Module):
    """H&E patch -> C-channel mIF logits, single forward pass.

    The ViT sees a resized view (``encoder_size``, default 224) because
    pathology foundation models are pretrained at a fixed resolution and
    interpolating their positional embeddings for arbitrary sizes is both
    implementation-specific and empirically lossy. Native-resolution detail
    comes from the conv stem, not from upsampling patch-14 tokens.
    """

    def __init__(
        self,
        encoder: ViTEncoder,
        decoder: DenseDecoder,
        encoder_size: int,
        native_size: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.encoder_size = encoder_size
        self.native_size = native_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.encoder_size or x.shape[-2] != self.encoder_size:
            vit_in = torch.nn.functional.interpolate(
                x,
                size=(self.encoder_size, self.encoder_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        else:
            vit_in = x
        features = self.encoder(vit_in)  # list of (B, D, gh, gw)
        return self.decoder(features, x)


def build_model(cfg: Any) -> nn.Module:
    """Instantiate the model described by a :class:`ModelConfig`."""
    m = cfg.model
    if m.arch == "nested_unet":
        return NestedUNet(
            in_channels=3,
            num_classes=m.num_channels,
            base_channels=m.unet_base_channels,
        )

    if m.arch == "flow_unet":
        if m.flow_use_vae:
            # latent flow: flow over the 4-ch VAE latent, conditioned on the
            # 4-ch latent of the (tiled) H&E montage
            return RectifiedFlowUNet(
                num_channels=4, cond_channels=4,
                base=m.flow_base_channels, levels=m.flow_levels,
            )
        rep = m.flow_representation
        nc = {"channels": m.num_channels, "mosaic": 1, "rgb_mosaic": 3}.get(rep)
        if nc is None:
            raise ValueError(f"unknown flow_representation {rep!r}")
        return RectifiedFlowUNet(
            num_channels=nc, base=m.flow_base_channels, levels=m.flow_levels
        )

    if m.arch == "flow_dit":
        if m.flow_dit_path:
            from diffusers import DiTTransformer2DModel  # delayed import: needs diffusers

            transformer = DiTTransformer2DModel.from_pretrained(
                m.flow_dit_path, subfolder="transformer"
            )
            return DiTFlow(transformer)
        nc, cc = (4, 4) if m.flow_use_vae else (
            {"channels": m.num_channels, "mosaic": 1, "rgb_mosaic": 3}[m.flow_representation], 3
        )
        return RectifiedFlowDiT(
            num_channels=nc, cond_channels=cc,
            patch=m.flow_dit_patch, hidden=m.flow_dit_hidden,
            depth=m.flow_dit_depth, heads=m.flow_dit_heads,
        )

    if m.arch == "sd2_markerwise":
        from .sd2 import MarkerWiseSD2UNet  # delayed import: needs diffusers

        return MarkerWiseSD2UNet(
            num_markers=m.num_channels, small=m.flow_sd2_small, sd2_path=m.flow_sd2_path
        )

    if m.arch == "sdxl_markerwise":
        from .sdxl import MarkerWiseSDXLUNet  # delayed import: needs diffusers

        return MarkerWiseSDXLUNet(
            num_markers=m.num_channels, unet_path=m.flow_sdxl_path, small=m.flow_sdxl_small
        )

    if m.arch != "vit_dpt":
        raise ValueError(f"unknown arch {m.arch!r}")

    encoder = build_encoder(
        spec=m.encoder,
        embed_dim=m.embed_dim,
        depth=m.encoder_depth,
        patch_size=m.encoder_patch_size,
        encoder_size=m.encoder_size,
        tap_fractions=m.tap_fractions,
        freeze=m.freeze_encoder,
        lora_rank=m.lora_rank,
        lora_alpha=m.lora_alpha,
        lora_targets=m.lora_targets,
        grad_checkpoint=m.grad_checkpoint,
    )

    token_grid = m.encoder_size // encoder.patch_size
    # `encoder=none` has no token maps to tap, whatever tap_fractions says.
    num_taps = 0 if encoder.embed_dim == 0 else len(m.tap_fractions)
    decoder = DenseDecoder(
        embed_dim=encoder.embed_dim,
        num_taps=num_taps,
        dec_dim=m.decoder_dim,
        num_channels=m.num_channels,
        native_size=cfg.data.patch_size,
        token_grid=token_grid,
        use_hr_stem=m.use_hr_stem,
        hr_channels=tuple(m.hr_stem_channels),
        dropout=m.dropout,
    )
    return VirtualMIFTranslator(encoder, decoder, m.encoder_size, cfg.data.patch_size)


__all__ = ["build_model", "VirtualMIFTranslator", "ViTEncoder", "NestedUNet"]
