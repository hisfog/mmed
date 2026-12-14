#!/usr/bin/env python
"""Train a virtual-mIF translator.

    python scripts/train.py --config configs.vit_pathology_21ch
    torchrun --nproc_per_node=8 scripts/train.py --config configs.vit_pathology_21ch

Overrides use dotted paths and are type-coerced against the config dataclasses:

    --override train.lr=1e-4 data.batch_size=32 model.encoder=hf:MahmoodLab/UNI2-h
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from mmed.config import add_config_args, apply_overrides, load_config
from mmed.data import build_dataloaders
from mmed.engine import fit
from mmed.flow_adapter import FlowAdapter
from mmed.sd2_adapter import SD2Adapter
from mmed.models import build_model
from mmed.utils import (
    cleanup_distributed,
    count_parameters,
    get_logger,
    humanize,
    is_main_process,
    log_main,
    seed_everything,
    setup_distributed,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--resume", action="store_true", help="resume from output_dir/last.pt")
    args, _ = parser.parse_known_args()

    cfg = apply_overrides(load_config(args.config), args.override)

    rank, world, local_rank = setup_distributed()
    logger = get_logger(logfile=os.path.join(cfg.output_dir, "train.log"))
    seed_everything(cfg.seed + rank)

    device = torch.device(
        f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    )
    log_main(logger, "config: %s  rank %d/%d  device %s", cfg.name, rank, world, device)

    loaders = build_dataloaders(cfg.data, rank=rank, world_size=world, seed=cfg.seed)
    if "train" not in loaders:
        logger.error("no training data found for manifest %s", cfg.data.manifest)
        return 1
    for split, ld in loaders.items():
        log_main(logger, "  %-5s %d batches x %d", split, len(ld), ld.batch_size)

    model = build_model(cfg).to(device)
    if getattr(model, "marker_wise", False):
        adapter = SD2Adapter(cfg, device)
    elif getattr(model, "flow", False):
        adapter = FlowAdapter(cfg, device)
    else:
        adapter = None
    log_main(
        logger,
        "model: %s total / %s trainable",
        humanize(count_parameters(model)),
        humanize(count_parameters(model, trainable_only=True)),
    )

    if world > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=cfg.model.freeze_encoder and cfg.model.lora_rank == 0,
        )

    try:
        result = fit(model, loaders, cfg, device, rank=rank, world_size=world, adapter=adapter)
    finally:
        cleanup_distributed()

    if is_main_process():
        logger.info("done: %s", result.get("val_best"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
