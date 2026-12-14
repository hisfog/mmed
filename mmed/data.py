"""Paired H&E / mIF patch data.

Manifest format
---------------
A CSV (or JSONL) with one row per patch pair:

    he_path,mif_path,split,slide_id,cancer_type
    /data/he/001/1234.npy,/data/mif/001/1234.npy,train,001,LUAD
    ...

``he_path``   : (H, W, 3) uint8 saved as .npy, or any PIL-readable image.
``mif_path``  : (C, H, W) float32 in [0, 1] saved as .npy, or a directory of
                per-channel images when ``cif_dir=True``.
``split``     : one of train / val / test.

Splitting by ``slide_id`` (not by patch) is the default: adjacent tiles from the
same slide are highly correlated, and a patch-level split silently leaks them
into the test set.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler


from .patchops import binarize_mif, otsu_threshold, tissue_fraction  # noqa: F401


# --------------------------------------------------------------------------- #
# Geometric transform shared by H&E and mIF
# --------------------------------------------------------------------------- #


class JointAugment:
    """Random flips/rotations applied identically to image and mask."""

    def __init__(self, hflip: float, vflip: float, rot90: bool) -> None:
        self.hflip = hflip
        self.vflip = vflip
        self.rot90 = rot90

    def __call__(self, he: np.ndarray, mif: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if np.random.rand() < self.hflip:
            he = he[:, ::-1]
            mif = mif[:, :, ::-1]
        if np.random.rand() < self.vflip:
            he = he[::-1]
            mif = mif[:, ::-1]
        if self.rot90:
            k = np.random.randint(0, 4)
            if k:
                he = np.rot90(he, k)
                mif = np.rot90(mif, k, axes=(1, 2))
        return np.ascontiguousarray(he), np.ascontiguousarray(mif)


def photometric_jitter(
    he: np.ndarray, color: float, stain: float
) -> np.ndarray:
    """Brightness/contrast + per-channel stain gain on H&E only."""
    x = he.astype(np.float32) / 255.0
    if color > 0:
        b = 1.0 + np.random.uniform(-color, color)
        c = 1.0 + np.random.uniform(-color, color)
        x = x * c + (b - 1.0) * 0.5
    if stain > 0:
        gains = 1.0 + np.random.uniform(-stain, stain, size=(1, 1, 3)).astype(np.float32)
        x = x * gains
    return np.clip(x, 0.0, 1.0) * 255.0


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class PairedPatchDataset(Dataset):
    """Yields (he_float[3,H,W], mif_binary[C,H,W]) pairs."""

    def __init__(
        self,
        manifest: str,
        split: str,
        data_cfg: Any,
        augment: bool = False,
    ) -> None:
        self.cfg = data_cfg
        df = self._read_manifest(manifest)
        if "split" not in df.columns:
            raise ValueError("manifest must contain a 'split' column")
        df = df[df["split"].astype(str).str.lower() == split.lower()].reset_index(drop=True)
        if df.empty:
            raise ValueError(
                f"no rows for split={split!r} in {manifest}; "
                f"available splits: {sorted(pd.read_csv(manifest)['split'].unique()) if manifest.endswith('.csv') else '?'}"
            )
        self.df = df
        self.augment = augment
        self.joint = (
            JointAugment(
                data_cfg.hflip, data_cfg.vflip, data_cfg.rot90
            )
            if augment
            else None
        )
        self._filtered: list[int] | None = None

    @staticmethod
    def _read_manifest(path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            raise FileNotFoundError(f"manifest not found: {path}")
        if path.endswith(".jsonl"):
            return pd.read_json(path, lines=True)
        df = pd.read_csv(path)
        if not {"he_path", "mif_path"}.issubset(df.columns):
            raise ValueError(
                f"manifest {path} needs columns he_path, mif_path; got {list(df.columns)}"
            )
        return df

    # -- io ------------------------------------------------------------- #

    def _load_he(self, path: str) -> np.ndarray:
        if path.endswith(".npy"):
            he = np.load(path)
        else:
            from PIL import Image

            with Image.open(path) as im:
                he = np.array(im.convert("RGB"))
        if he.ndim == 3 and he.shape[0] == 3 and he.shape[0] != he.shape[-1]:
            he = np.transpose(he, (1, 2, 0))
        if he.dtype != np.uint8:
            he = np.clip(he, 0, 255).astype(np.uint8)
        return he

    def _load_mif(self, path: str) -> np.ndarray:
        """Load a mIF stack as float32 (C, H, W) in [0, 1].

        The dtype decides the scale, not the observed maximum. Normalizing by
        ``mif.max()`` would rescale every patch to its own brightest pixel,
        which destroys the between-patch intensity differences that Otsu
        thresholding and every density metric depend on.
        """
        if path.endswith(".npz"):
            # Compressed binary target maps (e.g. Orion cell-positivity rasters)
            # would be ~1.2 MB/patch as raw .npy; zlib on sparse {0,255} maps
            # cuts that by an order of magnitude.
            with np.load(path) as f:
                raw = f["arr"]
        elif path.endswith(".npy"):
            raw = np.load(path)
        else:
            from PIL import Image

            with Image.open(path) as im:
                raw = np.array(im)
                if raw.ndim == 3 and raw.shape[-1] in (3, 4) and raw.dtype == np.uint8:
                    # Ambiguous RGB (last axis) vs CYX stack; only the latter has
                    # more than 4 channels, and RGB is never a valid mIF stack.
                    raw = np.transpose(raw, (2, 0, 1))
        if raw.ndim == 2:
            raw = raw[None]

        if raw.dtype == np.uint8:
            mif = raw.astype(np.float32) / 255.0
        elif raw.dtype == np.uint16:
            mif = raw.astype(np.float32) / 65535.0
        else:
            mif = raw.astype(np.float32)
            if mif.max() > 1.5:
                # float storage in raw intensity units; scale by the dtype's
                # plausible range rather than the patch maximum.
                mif = mif / (65535.0 if mif.max() > 255.0 else 255.0)
        return np.clip(mif, 0.0, 1.0)

    # -- filtering ------------------------------------------------------ #

    def _passes(self, he: np.ndarray, mif: np.ndarray) -> bool:
        cfg = self.cfg
        if cfg.min_tissue_frac > 0 and tissue_fraction(he) < cfg.min_tissue_frac:
            return False
        if cfg.min_total_activation > 0:
            if float(mif.sum()) < cfg.min_total_activation:
                return False
        return True

    def _resolve_index(self) -> list[int]:
        """Materialize the list of rows that survive blank filtering.

        Done lazily and cached, so filtering happens once per split rather than
        once per epoch. On a large manifest this is the dominant startup cost;
        set ``min_tissue_frac=0`` and ``min_total_activation=0`` to skip.
        """
        if self._filtered is not None:
            return self._filtered
        if self.cfg.min_tissue_frac <= 0 and self.cfg.min_total_activation <= 0:
            self._filtered = list(range(len(self.df)))
            return self._filtered
        keep = []
        for i in range(len(self.df)):
            row = self.df.iloc[i]
            he = self._load_he(row["he_path"])
            mif = self._load_mif(row["mif_path"])
            if self.cfg.binarize == "otsu" and mif.max() <= 1.5 and mif.dtype != np.uint8:
                # Already probability-like; peak near 1 means intensities.
                pass
            if self._passes(he, mif):
                keep.append(i)
        self._filtered = keep
        return keep

    # -- torch API ------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._resolve_index())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[self._resolve_index()[idx]]
        he = self._load_he(row["he_path"])
        mif = self._load_mif(row["mif_path"])

        if he.shape[0] != self.cfg.patch_size or he.shape[1] != self.cfg.patch_size:
            raise ValueError(
                f"patch {row['he_path']} is {he.shape[:2]}, config expects "
                f"{self.cfg.patch_size}x{self.cfg.patch_size}"
            )
        if mif.shape[1:] != he.shape[:2]:
            raise ValueError(
                f"H&E {he.shape[:2]} and mIF {mif.shape[1:]} patch sizes differ "
                f"({row['he_path']})"
            )
        if mif.shape[0] != self.cfg.num_channels:
            raise ValueError(
                f"mIF has {mif.shape[0]} channels, config expects {self.cfg.num_channels}"
            )

        if self.augment and self.joint is not None:
            he, mif = self.joint(he, mif)
            he = photometric_jitter(
                he, self.cfg.color_jitter, self.cfg.stain_jitter
            )

        if self.cfg.binarize == "otsu":
            mif = binarize_mif(mif, per_channel=self.cfg.otsu_per_channel)
        elif self.cfg.binarize == "none":
            mif = (mif > 0.5).astype(np.float32)
        else:
            raise ValueError(f"unknown binarize mode {self.cfg.binarize!r}")

        he_t = torch.from_numpy(np.ascontiguousarray(he)).permute(2, 0, 1).float()
        he_t = he_t / 255.0
        mean = torch.tensor(self.cfg.mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.cfg.std, dtype=torch.float32).view(3, 1, 1)
        he_t = (he_t - mean) / std

        mif_t = torch.from_numpy(np.ascontiguousarray(mif)).float()
        return he_t, mif_t


# --------------------------------------------------------------------------- #
# DataLoader factories
# --------------------------------------------------------------------------- #


def build_dataloaders(
    data_cfg: Any,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
) -> dict[str, DataLoader]:
    loaders: dict[str, DataLoader] = {}
    for split, is_train in (("train", True), ("val", False), ("test", False)):
        try:
            ds = PairedPatchDataset(
                data_cfg.manifest, split, data_cfg, augment=(is_train and data_cfg.augment)
            )
        except ValueError:
            # A missing split is not fatal: many projects train before curating
            # a test set.
            continue
        if len(ds) == 0:
            continue
        bs = data_cfg.batch_size if is_train else data_cfg.eval_batch_size
        sampler = None
        shuffle = is_train
        if world_size > 1:
            sampler = DistributedSampler(
                ds, num_replicas=world_size, rank=rank, shuffle=is_train,
                seed=seed, drop_last=is_train,
            )
            shuffle = False
        loaders[split] = DataLoader(
            ds,
            batch_size=bs,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=data_cfg.num_workers,
            pin_memory=data_cfg.pin_memory and torch.cuda.is_available(),
            drop_last=is_train,
            persistent_workers=(
                data_cfg.persistent_workers and data_cfg.num_workers > 0
            ),
            prefetch_factor=(
                data_cfg.prefetch_factor if data_cfg.num_workers > 0 else None
            ),
        )
    return loaders
