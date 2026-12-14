"""Orion-CRC pipeline tests: target construction, npz loading, manifest remap."""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmed.data import binarize_mif, otsu_threshold, tissue_fraction  # noqa: E402,F401
from scripts.orion_prepare import positivity_lut  # noqa: E402
from scripts.orion_remap_manifest import main as remap_main  # noqa: E402

MARKERS = ["CD8a", "Ki67", "Pan-CK"]
META = {
    "X_centroid": 10.0,
    "Y_centroid": 10.0,
    "Area": 100,
    "MajorAxisLength": 20.0,
    "MinorAxisLength": 10.0,
    "Eccentricity": 0.5,
    "Solidity": 0.9,
    "Extent": 0.7,
    "Orientation": 0.0,
}


def _cell_table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dark = rng.uniform(100, 200, size=(5, len(MARKERS)))
    bright = rng.uniform(5000, 20000, size=(5, len(MARKERS)))
    vals = np.where(rng.random((5, len(MARKERS))) > 0.5, bright, dark)
    df = pd.DataFrame(vals, columns=MARKERS)
    df.insert(0, "CellID", np.arange(1, 6))
    for k, v in META.items():
        df[k] = v
    return df


def test_positivity_lut_matches_thresholds():
    df = _cell_table()
    lut, thresholds, fractions = positivity_lut(df, MARKERS)

    assert lut.shape == (6, len(MARKERS))  # ids 1..5 -> size 6
    assert lut[0].sum() == 0  # background never positive
    assert set(np.unique(lut)) <= {0, 255}
    for c, m in enumerate(MARKERS):
        lv = np.log1p(df[m].to_numpy(np.float32))
        expect = (lv > thresholds[m]) * 255
        assert np.array_equal(lut[1:, c], expect.astype(np.uint8))
        assert abs(fractions[m] - (lv > thresholds[m]).mean()) < 1e-9


def test_positivity_lut_constant_marker_is_all_negative():
    df = _cell_table()
    df["Ki67"] = 150.0  # nothing to separate -> Otsu plateau at the only value
    lut, _, fractions = positivity_lut(df, MARKERS)
    c = MARKERS.index("Ki67")
    assert fractions["Ki67"] == 0.0
    assert lut[:, c].sum() == 0


def test_npz_mif_roundtrip_through_dataset(tmp_path):
    torch = pytest.importorskip("torch")
    from mmed.config import DataConfig
    from mmed.data import PairedPatchDataset

    c, h, w = 3, 32, 32
    tgt = np.zeros((c, h, w), dtype=np.uint8)
    tgt[0, 4:10, 4:10] = 255
    npz = tmp_path / "a_mif.npz"
    np.savez_compressed(npz, arr=tgt)

    from PIL import Image

    he = tmp_path / "a_he.jpg"
    Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(he)

    man = tmp_path / "manifest.csv"
    with open(man, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["he_path", "mif_path", "split", "slide_id"])
        wr.writerow([str(he), str(npz), "train", "S1"])

    cfg = DataConfig(
        patch_size=32, num_channels=c, binarize="none",
        min_tissue_frac=0.0, min_total_activation=0.0,
    )
    ds = PairedPatchDataset(str(man), "train", cfg, augment=False)
    he_t, mif_t = ds[0]
    assert he_t.shape == (3, 32, 32)
    assert mif_t.shape == (c, 32, 32)
    assert set(torch.unique(mif_t).tolist()) <= {0.0, 1.0}
    assert int(mif_t[0].sum()) == 36


def test_manifest_remap_rewrites_only_path_columns(tmp_path):
    man = tmp_path / "m.csv"
    with open(man, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["he_path", "mif_path", "split", "slide_id"])
        wr.writerow(["/data/x/a_he.jpg", "/data/x/a_mif.npz", "train", "S1"])
    out = tmp_path / "out.csv"
    sys.argv = [
        "remap", str(man), str(out), "--from", "/data/x", "--to", "/nfs/data/x",
    ]
    assert remap_main() == 0
    row = next(csv.DictReader(open(out)))
    assert row["he_path"] == "/nfs/data/x/a_he.jpg"
    assert row["mif_path"] == "/nfs/data/x/a_mif.npz"
    assert row["split"] == "train"
    assert row["slide_id"] == "S1"
