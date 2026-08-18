"""Seeding, logging, checkpointing, and small training helpers."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        torch.backends.cudnn.benchmark = True


def resolve_device(name: str) -> torch.device:
    """Resolve a device string, falling back to CPU when CUDA is unavailable."""
    if name.startswith("cuda") and not torch.cuda.is_available():
        logging.getLogger("mgdgt").warning("CUDA requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    return torch.device(name)


def get_logger(name: str = "mgdgt", log_file: Optional[str | Path] = None) -> logging.Logger:
    """Console logger, optionally mirrored to ``log_file``."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


class AverageMeter:
    """Running mean of a scalar."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def anneal_tau(epoch: int, total_epochs: int, tau_start: float = 1.0, tau_end: float = 0.1) -> float:
    """Linear annealing of the Gumbel-softmax temperature over training.

    Returns ``tau_start`` at the first epoch and ``tau_end`` at the last.
    """
    if total_epochs <= 1:
        return tau_end
    frac = min(max(epoch / (total_epochs - 1), 0.0), 1.0)
    return tau_start + frac * (tau_end - tau_start)


def save_checkpoint(path: str | Path, model, optimizer=None, epoch: int = 0, extra: Optional[Dict[str, Any]] = None) -> None:
    """Write a checkpoint containing weights, optimiser state, and config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model": model.state_dict(),
        "epoch": epoch,
        "config": getattr(model, "cfg", None).__dict__ if hasattr(model, "cfg") else None,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, model, optimizer=None, map_location: str = "cpu") -> Dict[str, Any]:
    """Restore weights (and optionally optimiser state) from a checkpoint."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    """Append one JSON record to a ``.jsonl`` history file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
