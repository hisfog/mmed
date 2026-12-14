"""mmed: H&E -> virtual multiplex immunofluorescence (mIF) translation.

Design note
-----------
The reference method (GigaTIME, Cell 2026) trains a 9.16M-parameter NestedUNet
with Dice+BCE on ~10M paired cells and reports Dice 0.72 on DAPI dropping to
~0.5 on membrane/cytoplasmic markers. Its own ablations show that a 1B-param
pretrained ViT yields only a "slight improvement in Dice" at ~10x compute, and
that an unpaired generative baseline (CycleGAN) collapses.

This codebase is built to test a sharper hypothesis: the gain from a
foundation model is in the *initialization and feature space*, not in
generative sampling. So we keep the single-forward-pass, paired-supervision
regime and swap the backbone for a same-domain pathology ViT plus a dense
decoder.

The ablation matrix intended by this repo is:

    nested_unet      -- faithful baseline (random init, 9.16M)
    vit_scratch      -- same ViT architecture, no pretraining  (isolates capacity)
    vit_natural      -- DINOv2 / ImageNet ViT                  (measures domain gap)
    vit_pathology    -- UNI / UNI2-h / Prov-GigaPath / Virchow2 (the hypothesis)
    vit_pathology_hr -- plus a high-resolution conv stem        (detail recovery)
"""

__version__ = "0.1.0"

NUM_MIF_CHANNELS = 21

# Order matters: it defines the channel axis of every predicted mIF tensor.
# Follows Table 1 of the reference paper.
MIF_CHANNELS = (
    "DAPI",
    "CD3",
    "CD4",
    "CD8",
    "CD20",
    "CD68",
    "CD138",
    "CD14",
    "CD16",
    "CD11c",
    "CD34",
    "PD-1",
    "PD-L1",
    "Ki67",
    "PHH3",
    "Caspase3",
    "T-bet",
    "Tryptase",
    "Transgelin",
    "CK",
    "Actin",
)

# Localization is used by the per-subcellular-compartment evaluation, and it is
# a strong predictor of achievable Dice in the reference paper (nuclear markers
# translate far better than cytoplasmic/surface ones).
MIF_LOCALIZATION = {
    "DAPI": "nuclear",
    "PHH3": "nuclear",
    "Ki67": "nuclear",
    "T-bet": "nuclear",
    "CD4": "surface",
    "CD138": "surface",
    "CD11c": "surface",
    "CD14": "surface",
    "CD3": "surface",
    "CD8": "surface",
    "CD20": "surface",
    "CD16": "surface",
    "CD34": "surface",
    "PD-1": "surface",
    "PD-L1": "surface",
    "CD68": "cytoplasmic",
    "Tryptase": "cytoplasmic",
    "Caspase3": "cytoplasmic",
    "Transgelin": "cytoplasmic",
    "CK": "cytoplasmic",
    "Actin": "cytoplasmic",
}
