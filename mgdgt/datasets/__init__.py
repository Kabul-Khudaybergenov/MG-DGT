"""Dataset loaders for MG-DGT."""

from __future__ import annotations

from typing import Tuple

from torch.utils.data import DataLoader, Dataset

from ..config import DataConfig, TrainConfig
from .ntu import (
    MUTUAL_CLASSES,
    NUM_CLASSES,
    NTUSkeletonDataset,
    SyntheticSkeletonDataset,
    centre_skeleton,
    resample_sequence,
)

__all__ = [
    "MUTUAL_CLASSES",
    "NUM_CLASSES",
    "NTUSkeletonDataset",
    "SyntheticSkeletonDataset",
    "build_datasets",
    "build_dataloaders",
    "centre_skeleton",
    "resample_sequence",
]


def build_datasets(cfg: DataConfig, num_persons: int = 2, mutual_only: bool = False) -> Tuple[Dataset, Dataset]:
    """Build the train and test datasets described by ``cfg``."""
    if cfg.dataset == "synthetic":
        common = dict(seq_len=cfg.seq_len, num_persons=num_persons, num_classes=10)
        return (
            SyntheticSkeletonDataset(num_samples=512, seed=0, **common),
            SyntheticSkeletonDataset(num_samples=128, seed=1, **common),
        )

    common = dict(
        path=cfg.data_path,
        dataset=cfg.dataset,
        split=cfg.split,
        seq_len=cfg.seq_len,
        num_persons=num_persons,
        time_scale=cfg.time_scale,
        fps=cfg.fps,
        centre_joint=cfg.centre_joint,
        mutual_only=mutual_only,
    )
    return (
        NTUSkeletonDataset(subset="train", **common),
        NTUSkeletonDataset(subset="test", **common),
    )


def build_dataloaders(
    cfg: DataConfig, train_cfg: TrainConfig, num_persons: int = 2, mutual_only: bool = False
) -> Tuple[DataLoader, DataLoader]:
    """Build train and test dataloaders."""
    train_set, test_set = build_datasets(cfg, num_persons, mutual_only)
    loader_kwargs = dict(
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    train_loader = DataLoader(
        train_set, batch_size=train_cfg.batch_size, shuffle=True, drop_last=True, **loader_kwargs
    )
    test_loader = DataLoader(
        test_set, batch_size=train_cfg.batch_size, shuffle=False, drop_last=False, **loader_kwargs
    )
    return train_loader, test_loader
