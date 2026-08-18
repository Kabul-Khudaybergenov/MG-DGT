"""Training and evaluation loops.

The whole model is trained end to end by minimising the cross-entropy loss of
Equation (15); no auxiliary loss is used, and the gradient reaches the edge
predictor through the Gumbel-softmax relaxation.  The only schedule applied to
the graph module is the linear annealing of the temperature from 1.0 to 0.1
over training.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config
from .metrics import mean_class_accuracy, topk_accuracy
from .model import MGDGT
from .utils import (
    AverageMeter,
    anneal_tau,
    append_jsonl,
    get_logger,
    save_checkpoint,
)


def _build_grad_scaler(device: torch.device):
    """Gradient scaler for mixed precision, across PyTorch versions.

    ``torch.amp.GradScaler`` is the current spelling; older releases only have
    the ``torch.cuda.amp`` one.
    """
    try:
        return torch.amp.GradScaler(device.type)
    except (AttributeError, TypeError):  # PyTorch < 2.4
        return torch.cuda.amp.GradScaler()


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """Adam at ``1e-4`` by default, as in Section 4.3."""
    name = cfg.train.optimizer.lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.train.lr, momentum=0.9, weight_decay=cfg.train.weight_decay, nesterov=True)
    raise ValueError(f"unknown optimizer {cfg.train.optimizer!r}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config):
    name = cfg.train.scheduler.lower()
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    if name == "step":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[int(cfg.train.epochs * 0.6), int(cfg.train.epochs * 0.85)], gamma=0.1
        )
    raise ValueError(f"unknown scheduler {cfg.train.scheduler!r}")


def _to_device(batch: Dict[str, torch.Tensor], device: torch.device):
    x = batch["skeleton"].to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)
    delta = batch["delta"].to(device, non_blocking=True)
    # A constant unit delta is passed as a scalar so the division is skipped.
    if torch.allclose(delta, torch.ones_like(delta)):
        delta = 1.0
    return x, y, delta


def train_one_epoch(
    model: MGDGT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    cfg: Config,
    epoch: int,
    scaler=None,
    logger=None,
) -> Dict[str, float]:
    """One training epoch; returns the mean loss and top-1 accuracy."""
    model.train()
    tau = anneal_tau(epoch, cfg.train.epochs, cfg.model.tau_start, cfg.model.tau_end)
    model.set_tau(tau)

    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    start = time.time()

    for step, batch in enumerate(loader):
        x, y, delta = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=bool(scaler)):
            logits = model(x, delta).logits
            loss = criterion(logits, y)

        if scaler is not None:
            scaler.scale(loss).backward()
            if cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()

        n = y.numel()
        loss_meter.update(loss.item(), n)
        acc_meter.update(topk_accuracy(logits.detach().float(), y)[1], n)

        if logger and cfg.train.log_interval and step % cfg.train.log_interval == 0:
            logger.info(
                f"epoch {epoch:3d} | step {step:5d}/{len(loader)} | tau {tau:.3f} | "
                f"loss {loss_meter.avg:.4f} | top1 {acc_meter.avg:.2f}%"
            )

    return {
        "loss": loss_meter.avg,
        "top1": acc_meter.avg,
        "tau": tau,
        "time": time.time() - start,
    }


@torch.no_grad()
def evaluate(
    model: MGDGT,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    collect_predictions: bool = False,
) -> Dict[str, object]:
    """Evaluate top-1/top-5 accuracy on a loader.

    The graph module is in inference mode here, so the adjacency is obtained by
    thresholding the edge probabilities at 0.5 rather than by sampling.
    """
    model.eval()
    loss_meter = AverageMeter()
    preds, targets = [], []

    for batch in loader:
        x, y, delta = _to_device(batch, device)
        logits = model(x, delta).logits.float()
        loss_meter.update(criterion(logits, y).item(), y.numel())
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.cpu().numpy())

    preds_np = np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)
    targets_np = np.concatenate(targets) if targets else np.zeros(0, dtype=np.int64)
    top1 = 100.0 * float((preds_np == targets_np).mean()) if preds_np.size else 0.0

    result: Dict[str, object] = {
        "loss": loss_meter.avg,
        "top1": top1,
        "mean_class": mean_class_accuracy(preds_np, targets_np, num_classes) if preds_np.size else 0.0,
    }
    if collect_predictions:
        result["predictions"] = preds_np
        result["targets"] = targets_np
    return result


def fit(
    model: MGDGT,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: Config,
    device: torch.device,
    logger=None,
) -> Tuple[float, Dict[str, object]]:
    """Full training run; returns the best top-1 accuracy and the final metrics.

    Checkpoints (``last.pt``, ``best.pt``) and a ``history.jsonl`` log are
    written to ``cfg.train.out_dir``.
    """
    logger = logger or get_logger("mgdgt")
    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    scaler = _build_grad_scaler(device) if (cfg.train.amp and device.type == "cuda") else None

    best = 0.0
    metrics: Dict[str, object] = {}
    for epoch in range(cfg.train.epochs):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device, cfg, epoch, scaler, logger)
        if scheduler is not None:
            scheduler.step()

        record = {"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}}
        if (epoch + 1) % cfg.train.eval_interval == 0 or epoch == cfg.train.epochs - 1:
            metrics = evaluate(model, test_loader, criterion, device, cfg.model.num_classes)
            record.update({f"test_{k}": v for k, v in metrics.items()})
            logger.info(
                f"epoch {epoch:3d} | train loss {tr['loss']:.4f} top1 {tr['top1']:.2f}% | "
                f"test loss {metrics['loss']:.4f} top1 {metrics['top1']:.2f}% | {tr['time']:.1f}s"
            )
            if float(metrics["top1"]) > best:
                best = float(metrics["top1"])
                save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, {"top1": best})

        append_jsonl(out_dir / "history.jsonl", record)
        save_checkpoint(out_dir / "last.pt", model, optimizer, epoch, {"top1": best})

    logger.info(f"best top-1 accuracy: {best:.2f}%")
    return best, metrics
