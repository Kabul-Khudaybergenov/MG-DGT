"""Evaluation metrics: top-k accuracy, per-class accuracy, confusion matrix.

Top-1 accuracy is the figure reported throughout the paper; the per-class and
confusion-matrix helpers back the analysis figures.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, ks: Sequence[int] = (1,)) -> Dict[int, float]:
    """Top-k accuracy in percent for each ``k``."""
    maxk = min(max(ks), logits.shape[1])
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    correct = pred.eq(targets.view(-1, 1))
    n = targets.numel()
    return {k: 100.0 * correct[:, : min(k, maxk)].any(dim=1).sum().item() / max(n, 1) for k in ks}


def confusion_matrix(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    """Row-normalisable confusion matrix with rows indexed by the true class."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (targets.astype(np.int64), preds.astype(np.int64)), 1)
    return cm


def per_class_accuracy(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    """Recall of each class in percent; classes with no samples yield NaN."""
    cm = confusion_matrix(preds, targets, num_classes)
    support = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = 100.0 * np.diag(cm) / support
    return np.where(support > 0, acc, np.nan)


def mean_class_accuracy(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    """Mean of the per-class recalls, ignoring empty classes."""
    return float(np.nanmean(per_class_accuracy(preds, targets, num_classes)))
