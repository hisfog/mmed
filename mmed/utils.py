"""Small shared utilities: seeding, logging, meters, checkpoints, DDP."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from typing import Any, Iterable

import numpy as np
import torch
import torch.distributed as dist


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

_LOGGER_NAME = "mmed"


def get_logger(name: str = _LOGGER_NAME, logfile: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if logfile:
        os.makedirs(os.path.dirname(os.path.abspath(logfile)), exist_ok=True)
        fh = logging.FileHandler(logfile)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def is_main_process() -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def log_main(logger: logging.Logger, msg: str, *args: Any) -> None:
    if is_main_process():
        logger.info(msg, *args)


# --------------------------------------------------------------------------- #
# DDP
# --------------------------------------------------------------------------- #


def setup_distributed() -> tuple[int, int, int]:
    """Initialize DDP if launched by torchrun; return (rank, world, local_rank)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local_rank = 0, 1, 0

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if world > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world)
    return rank, world, local_rank


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def reduce_mean(value: float, device: torch.device) -> float:
    """All-reduce a scalar mean across ranks (no-op in single process)."""
    if not (dist.is_available() and dist.is_initialized()):
        return value
    t = torch.tensor([value], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / dist.get_world_size()).item()


# --------------------------------------------------------------------------- #
# Metrics bookkeeping
# --------------------------------------------------------------------------- #


class AverageMeter:
    """Running mean with optional per-key weights."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.counts: dict[str, float] = {}

    def update(self, key: str, value: float, n: float = 1.0) -> None:
        self.sums[key] = self.sums.get(key, 0.0) + float(value) * n
        self.counts[key] = self.counts.get(key, 0.0) + float(n)

    def update_dict(self, d: dict[str, float], n: float = 1.0) -> None:
        for k, v in d.items():
            self.update(k, v, n)

    def mean(self, key: str) -> float:
        c = self.counts.get(key, 0.0)
        return self.sums[key] / c if c else 0.0

    def means(self) -> dict[str, float]:
        return {k: self.mean(k) for k in self.sums}

    def reset(self) -> None:
        self.sums.clear()
        self.counts.clear()


class Timer:
    def __init__(self) -> None:
        self.start = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start

    def __enter__(self) -> "Timer":
        self.start = time.time()
        return self

    def __exit__(self, *exc: Any) -> None:
        pass


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    best_metric: float = 0.0,
    config: Any = None,
    ema: torch.nn.Module | None = None,
    extra: dict | None = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "config": config.to_dict() if hasattr(config, "to_dict") else config,
    }
    if ema is not None:
        state["ema"] = ema.state_dict()
    if extra:
        state.update(extra)
    # Write-then-rename so a killed job never leaves a truncated .pt behind.
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None and "model" in state:
        missing, unexpected = unwrap(model).load_state_dict(
            state["model"], strict=strict
        )
        if missing or unexpected:
            get_logger().warning(
                "checkpoint load: %d missing, %d unexpected keys",
                len(missing),
                len(unexpected),
            )
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state


def prune_checkpoints(directory: str, keep_last: int, prefix: str = "epoch_") -> None:
    """Keep only the newest ``keep_last`` epoch checkpoints."""
    if keep_last <= 0 or not os.path.isdir(directory):
        return
    files = []
    for name in os.listdir(directory):
        if name.startswith(prefix) and name.endswith(".pt"):
            files.append((os.path.getmtime(os.path.join(directory, name)), name))
    files.sort(reverse=True)
    for _, name in files[keep_last:]:
        try:
            os.remove(os.path.join(directory, name))
        except OSError:
            pass


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(
        p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only)
    )


def humanize(n: float) -> str:
    for unit in ("", "K", "M", "B"):
        if abs(n) < 1000:
            return f"{n:.2f}{unit}"
        n /= 1000.0
    return f"{n:.2f}T"
