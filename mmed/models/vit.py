"""ViT encoders: HuggingFace, timm, from-scratch, or none.

Every backend returns the same thing: a list of feature maps at the ViT token
grid, one per tapped layer, each ``(B, embed_dim, gh, gw)``. The dense decoder
only knows about that list, so backbones are swappable without touching it.

Backend specs
-------------
``hf:<repo_or_path>``   transformers ``AutoModel`` (DINOv2, UNI, UNI2-h, ...)
``timm:<model_name>``   timm ``create_model`` (requires the optional extra)
``scratch``             randomly initialized ViT, same architecture
``none``                no encoder; the decoder runs on the conv stem alone
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# From-scratch ViT (no external weights, no timm)
# --------------------------------------------------------------------------- #


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, heads, batch_first=True, dropout=drop, bias=True
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.mlp(self.norm2(x))


class ScratchViT(nn.Module):
    """Minimal ViT used for the ``vit_scratch`` ablation and for offline tests.

    Deliberately plain: no relative position bias, no registers. It exists so
    the "does pretraining matter?" comparison uses an identical architecture
    and an identical parameter budget apart from the weights themselves.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int | None = None,
        patch_size: int = 14,
        image_size: int = 224,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.image_size = image_size
        grid = image_size // patch_size
        self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [_Block(embed_dim, num_heads or max(1, embed_dim // 64), drop=drop)
             for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def interpolate_pos_encoding(self, h: torch.Tensor) -> torch.Tensor:
        """Bicubic-resize the positional grid when the input size differs.

        ``h`` is the token sequence *including* the class token. Kept because
        the smoke config and any non-224 crop need it; at the pretrained grid
        this is a no-op.
        """
        n_patch = h.shape[1] - 1
        grid = int(round(math.sqrt(n_patch)))
        base = int(round(math.sqrt(self.pos_embed.shape[1] - 1)))
        if grid == base:
            return self.pos_embed
        dim = self.pos_embed.shape[-1]
        pe = (
            self.pos_embed[:, 1:]
            .reshape(1, base, base, dim)
            .permute(0, 3, 1, 2)
            .float()
        )
        pe = F.interpolate(pe, size=(grid, grid), mode="bicubic", align_corners=False)
        pe = pe.flatten(2).transpose(1, 2)
        return torch.cat(
            [self.pos_embed[:, :1], pe.type_as(self.pos_embed)], dim=1
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b = x.shape[0]
        h = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, D)
        cls = self.cls_token.expand(b, -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = h + self.interpolate_pos_encoding(h)
        states: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h)
            states.append(self.norm(h))
        return states


# --------------------------------------------------------------------------- #
# Wrappers
# --------------------------------------------------------------------------- #


class ViTEncoder(nn.Module):
    """Common interface: forward(x) -> list[(B, D, gh, gw)]."""

    def __init__(self, embed_dim: int, patch_size: int, grid_size: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.grid_size = grid_size

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _tokens_to_maps(
        tokens: torch.Tensor, grid: int, prefix: int
    ) -> torch.Tensor:
        """(B, prefix + grid*grid, D) -> (B, D, grid, grid) using trailing tokens."""
        b, n, d = tokens.shape
        need = grid * grid
        if n < need + prefix:
            raise ValueError(
                f"encoder returned {n} tokens but {need + prefix} expected "
                f"(grid={grid}, prefix={prefix})"
            )
        patch_tokens = tokens[:, n - need :, :]
        return patch_tokens.transpose(1, 2).reshape(b, d, grid, grid)


class HFViTEncoder(ViTEncoder):
    """transformers ``AutoModel`` wrapper.

    UNI2-h and Prov-GigaPath ship custom code; both are loadable this way with
    ``trust_remote_code=True``. We only ever read ``output_hidden_states`` and
    the trailing patch tokens, which is layout-independent across models that
    prepend class/register tokens.
    """

    def __init__(
        self,
        repo: str,
        encoder_size: int,
        tap_fractions: Sequence[float],
        grad_checkpoint: bool = False,
    ) -> None:
        from transformers import AutoModel  # heavy import, keep local

        model = AutoModel.from_pretrained(repo, trust_remote_code=True)
        cfg = model.config
        embed_dim = int(getattr(cfg, "hidden_size", 768))
        patch_size = int(getattr(cfg, "patch_size", 14))
        depth = int(getattr(cfg, "num_hidden_layers", 12))
        super().__init__(embed_dim, patch_size, encoder_size // patch_size)
        self.model = model
        self.depth = depth
        self.tap_indices = self._tap_indices(depth, tap_fractions)
        if grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    @staticmethod
    def _tap_indices(depth: int, fractions: Sequence[float]) -> list[int]:
        idx = []
        for f in fractions:
            i = min(max(int(round(f * depth)), 1), depth)
            idx.append(i)  # hidden_states index; 0 is the embedding output
        return idx

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        grid = x.shape[-1] // self.patch_size
        kwargs: dict[str, Any] = {"output_hidden_states": True}
        try:
            out = self.model(pixel_values=x, **kwargs)
        except TypeError:
            out = self.model(x, **kwargs)
        states = getattr(out, "hidden_states", None)
        if states is None:
            states = [getattr(out, "last_hidden_state")]
        maps = []
        for i in self.tap_indices:
            h = states[min(i, len(states) - 1)]
            # Trailing tokens are patch tokens for every HF ViT we target.
            maps.append(self._tokens_to_maps(h, grid, prefix=h.shape[1] - grid * grid))
        return maps


class TimmViTEncoder(ViTEncoder):
    def __init__(
        self,
        name: str,
        encoder_size: int,
        tap_fractions: Sequence[float],
        pretrained: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        import timm

        model = timm.create_model(
            name,
            pretrained=pretrained,
            num_classes=0,
            img_size=encoder_size,
            dynamic_img_size=True,
        )
        embed_dim = int(getattr(model, "embed_dim", getattr(model, "num_features", 768)))
        patch_size = int(getattr(getattr(model, "patch_embed", None), "patch_size", 16))
        if isinstance(patch_size, (tuple, list)):
            patch_size = int(patch_size[0])
        depth = len(getattr(model, "blocks", []))
        super().__init__(embed_dim, patch_size, encoder_size // patch_size)
        self.model = model
        self.depth = depth
        self.tap_indices = HFViTEncoder._tap_indices(depth, tap_fractions)
        if grad_checkpoint:
            try:
                model.set_grad_checkpointing(True)
            except Exception:
                pass

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        grid = x.shape[-1] // self.patch_size
        try:
            tokens = self.model.forward_intermediates(
                x, indices=self.tap_indices, output_fmt="NCHW", intermediates_only=True
            )
            return [t for t in tokens]
        except Exception:
            states = self.model.forward_intermediates(x, output_fmt="NLC")
            outs = []
            for i in self.tap_indices:
                h = states[min(i, len(states) - 1)]
                if h.ndim == 4:
                    outs.append(h)
                else:
                    outs.append(self._tokens_to_maps(h, grid, prefix=1))
            return outs


class NullEncoder(ViTEncoder):
    """No ViT; the decoder runs on the HR stem only."""

    def __init__(self, encoder_size: int, tap_fractions: Sequence[float]) -> None:
        super().__init__(embed_dim=0, patch_size=16, grid_size=encoder_size // 16)
        self.n_taps = len(tap_fractions)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return []


# --------------------------------------------------------------------------- #
# LoRA
# --------------------------------------------------------------------------- #


class LoRALinear(nn.Module):
    """Minimal LoRA wrapper: y = W x + b + (alpha / r) * B A x."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        # B starts at zero so the model is unchanged at step 0.
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x @ self.lora_a.t()) @ self.lora_b.t()
        return out + delta * self.scale


def apply_lora(model: nn.Module, rank: int, alpha: float, targets: Sequence[str]) -> int:
    """Wrap matching ``nn.Linear`` modules with LoRA. Returns the count wrapped."""
    if rank <= 0:
        return 0
    wrapped = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(t in name for t in targets):
            continue
        parent_path, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, leaf, LoRALinear(module, rank, alpha))
        wrapped += 1
    return wrapped


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def build_encoder(
    spec: str,
    embed_dim: int = 768,
    depth: int = 12,
    patch_size: int = 14,
    encoder_size: int = 224,
    tap_fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    freeze: bool = True,
    lora_rank: int = 0,
    lora_alpha: float = 16.0,
    lora_targets: Sequence[str] = ("qkv",),
    grad_checkpoint: bool = False,
) -> ViTEncoder:
    if spec in ("none", "", None):
        return NullEncoder(encoder_size, tap_fractions)

    if spec.startswith("hf:"):
        enc: ViTEncoder = HFViTEncoder(
            spec[3:], encoder_size, tap_fractions, grad_checkpoint
        )
    elif spec.startswith("timm:"):
        enc = TimmViTEncoder(
            spec[5:], encoder_size, tap_fractions, True, grad_checkpoint
        )
    elif spec.startswith("timm_scratch:"):
        enc = TimmViTEncoder(
            spec[len("timm_scratch:"):], encoder_size, tap_fractions, False,
            grad_checkpoint,
        )
    elif spec == "scratch":
        backbone = ScratchViT(
            embed_dim=embed_dim,
            depth=depth,
            patch_size=patch_size,
            image_size=encoder_size,
        )
        enc = _ScratchEncoder(backbone, encoder_size, tap_fractions)
    else:
        raise ValueError(
            f"unknown encoder spec {spec!r}; use hf:<repo>, timm:<name>, "
            "timm_scratch:<name>, scratch, or none"
        )

    if freeze:
        for p in enc.parameters():
            p.requires_grad = False
        n = apply_lora(enc, lora_rank, lora_alpha, lora_targets)
        if lora_rank > 0 and n == 0:
            raise RuntimeError(
                "lora_rank > 0 but no Linear matched "
                f"targets={list(lora_targets)}; check the backbone's layer names"
            )
    return enc


class _ScratchEncoder(ViTEncoder):
    def __init__(
        self,
        backbone: ScratchViT,
        encoder_size: int,
        tap_fractions: Sequence[float],
    ) -> None:
        super().__init__(
            backbone.embed_dim, backbone.patch_size, encoder_size // backbone.patch_size
        )
        self.backbone = backbone
        self.tap_indices = HFViTEncoder._tap_indices(
            len(backbone.blocks), tap_fractions
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        grid = x.shape[-1] // self.patch_size
        states = self.backbone(x)
        out = []
        for i in self.tap_indices:
            h = states[min(i - 1, len(states) - 1)]
            out.append(self._tokens_to_maps(h, grid, prefix=1))
        return out
