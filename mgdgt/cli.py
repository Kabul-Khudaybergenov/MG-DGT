"""Command-line interface for MG-DGT.

Motion-Guided Dynamic Graph Construction with Kinematic-Aware Transformer for
Skeleton Action Recognition.

Subcommands
-----------
    train     train the model on NTU RGB+D 60/120 (or the synthetic set)
    eval      evaluate a checkpoint and optionally dump a confusion matrix
    profile   parameters, FLOPs, latency, throughput, memory, stage breakdown
    graph     statistics of the learned dynamic graph (edges per frame, IoU)
    demo      end-to-end smoke test on synthetic data, no dataset required

Examples
--------
    python main.py train   --config configs/ntu60_xsub.yaml --data-path data/ntu60.npz
    python main.py eval    --config configs/ntu60_xsub.yaml --checkpoint runs/ntu60_xsub/best.pt
    python main.py profile --config configs/ntu60_xsub.yaml --fp16
    python main.py demo    --epochs 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch.nn as nn

from .config import Config
from .datasets import build_dataloaders, NUM_CLASSES
from .engine import evaluate, fit
from .metrics import confusion_matrix, per_class_accuracy
from .model import build_model, count_parameters
from .profiling import profile_model
from .utils import get_logger, load_checkpoint, resolve_device, set_seed


# ----------------------------------------------------------------------
# argument parsing


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=str, default=None, help="YAML or JSON config file")
    p.add_argument("--dataset", type=str, default=None, choices=["ntu60", "ntu120", "synthetic"])
    p.add_argument("--split", type=str, default=None, choices=["xsub", "xview", "xset"])
    p.add_argument("--data-path", type=str, default=None, help="preprocessed .npz archive")
    p.add_argument("--seq-len", type=int, default=None, help="T, the resampled sequence length")
    p.add_argument("--time-scale", type=str, default=None, choices=["normalised", "physical"])
    p.add_argument("--graph", type=str, default=None,
                   choices=["motion_guided", "physical", "global_learned", "channel_refined", "sequence_actional"])
    p.add_argument("--gat-layers", type=int, default=None)
    p.add_argument("--gat-heads", type=int, default=None, help="H")
    p.add_argument("--depth", type=int, default=None, help="L, Transformer layers")
    p.add_argument("--embed-dim", type=int, default=None, help="D")
    p.add_argument("--edge-threshold", type=float, default=None)
    p.add_argument("--tau-end", type=float, default=None)
    p.add_argument("--no-velocity", action="store_true", help="zero the velocity entries (ablation)")
    p.add_argument("--no-limb-angles", action="store_true", help="zero the limb-angle entries (ablation)")
    p.add_argument("--no-gat", action="store_true", help="flatten and project instead of the GAT (ablation)")
    p.add_argument("--no-gumbel", action="store_true", help="use the dense learned adjacency (ablation)")
    p.add_argument("--no-transformer", action="store_true", help="average-pool over frames (ablation)")
    p.add_argument("--person-fusion", type=str, default=None, choices=["max", "mean", "primary"])
    p.add_argument("--mutual-only", action="store_true", help="restrict to the mutual-action subset")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out-dir", type=str, default=None)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mg-dgt",
        description="Motion-Guided Dynamic Graph Transformer for skeleton action recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="train the model")
    _add_common(tr)
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--lr", type=float, default=None)
    tr.add_argument("--amp", action="store_true", help="mixed-precision training")
    tr.add_argument("--resume", type=str, default=None)

    ev = sub.add_parser("eval", help="evaluate a checkpoint")
    _add_common(ev)
    ev.add_argument("--checkpoint", type=str, required=True)
    ev.add_argument("--save-confusion", type=str, default=None, help="write the confusion matrix as .npy")
    ev.add_argument("--save-per-class", type=str, default=None, help="write per-class accuracy as .csv")

    pr = sub.add_parser("profile", help="measure parameters, FLOPs, latency and memory")
    _add_common(pr)
    pr.add_argument("--checkpoint", type=str, default=None)
    pr.add_argument("--fp16", action="store_true")
    pr.add_argument("--runs", type=int, default=200)
    pr.add_argument("--warmup", type=int, default=50)
    pr.add_argument("--json", type=str, default=None, help="write the report to this path")

    gr = sub.add_parser("graph", help="statistics of the learned dynamic graph")
    _add_common(gr)
    gr.add_argument("--checkpoint", type=str, default=None)
    gr.add_argument("--num-batches", type=int, default=16)
    gr.add_argument("--save-adjacency", type=str, default=None, help="write one batch of adjacencies as .npy")

    dm = sub.add_parser("demo", help="end-to-end smoke test on synthetic data")
    _add_common(dm)
    dm.add_argument("--epochs", type=int, default=3)

    return p


def config_from_args(args: argparse.Namespace) -> Config:
    """Load a config file (if given) and apply the command-line overrides."""
    cfg = Config.load(args.config) if args.config else Config()

    overrides = {
        "data.dataset": args.dataset,
        "data.split": args.split,
        "data.data_path": args.data_path,
        "data.seq_len": args.seq_len,
        "data.time_scale": args.time_scale,
        "model.graph": args.graph,
        "model.gat_layers": args.gat_layers,
        "model.gat_heads": args.gat_heads,
        "model.depth": args.depth,
        "model.embed_dim": args.embed_dim,
        "model.edge_threshold": args.edge_threshold,
        "model.tau_end": args.tau_end,
        "model.person_fusion": args.person_fusion,
        "train.batch_size": args.batch_size,
        "train.device": args.device,
        "train.seed": args.seed,
        "train.out_dir": args.out_dir,
        "train.epochs": getattr(args, "epochs", None),
        "train.lr": getattr(args, "lr", None),
        "train.resume": getattr(args, "resume", None),
    }
    cfg.override({k: v for k, v in overrides.items() if v is not None})

    if args.no_velocity:
        cfg.model.use_velocity = False
    if args.no_limb_angles:
        cfg.model.use_limb_angles = False
    if args.no_gat:
        cfg.model.use_gat = False
    if args.no_gumbel:
        cfg.model.use_gumbel = False
    if args.no_transformer:
        cfg.model.use_transformer = False
    if getattr(args, "amp", False):
        cfg.train.amp = True

    if cfg.data.dataset in NUM_CLASSES:
        cfg.model.num_classes = NUM_CLASSES[cfg.data.dataset]
    elif cfg.data.dataset == "synthetic":
        cfg.model.num_classes = 10

    valid = {"ntu60": ("xsub", "xview"), "ntu120": ("xsub", "xset")}
    if cfg.data.dataset in valid and cfg.data.split not in valid[cfg.data.dataset]:
        raise SystemExit(
            f"split {cfg.data.split!r} is not defined for {cfg.data.dataset}; "
            f"choose from {valid[cfg.data.dataset]}"
        )
    return cfg


# ----------------------------------------------------------------------
# commands


def cmd_train(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    logger = get_logger("mgdgt", Path(cfg.train.out_dir) / "train.log")

    train_loader, test_loader = build_dataloaders(
        cfg.data, cfg.train, cfg.model.num_persons, args.mutual_only
    )
    model = build_model(cfg.model, cfg.data.seq_len).to(device)

    logger.info(f"device: {device} | parameters: {count_parameters(model)/1e6:.2f} M")
    logger.info(f"dataset: {cfg.data.dataset}/{cfg.data.split} | "
                f"train {len(train_loader.dataset)} | test {len(test_loader.dataset)}")
    logger.info(f"graph: {cfg.model.graph} | T={cfg.data.seq_len} H={cfg.model.gat_heads} "
                f"L={cfg.model.depth} D={cfg.model.embed_dim}")

    if cfg.train.resume:
        ckpt = load_checkpoint(cfg.train.resume, model, map_location=str(device))
        logger.info(f"resumed from {cfg.train.resume} (epoch {ckpt.get('epoch', '?')})")

    best, _ = fit(model, train_loader, test_loader, cfg, device, logger)
    print(json.dumps({"best_top1": best, "out_dir": cfg.train.out_dir}, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    logger = get_logger("mgdgt")

    _, test_loader = build_dataloaders(cfg.data, cfg.train, cfg.model.num_persons, args.mutual_only)
    model = build_model(cfg.model, cfg.data.seq_len).to(device)
    load_checkpoint(args.checkpoint, model, map_location=str(device))
    model.set_tau(cfg.model.tau_end)

    result = evaluate(model, test_loader, nn.CrossEntropyLoss(), device, cfg.model.num_classes,
                      collect_predictions=True)
    preds = result.pop("predictions")
    targets = result.pop("targets")

    logger.info(f"top-1 {result['top1']:.2f}% | mean-class {result['mean_class']:.2f}% | "
                f"loss {result['loss']:.4f}")

    if args.save_confusion:
        cm = confusion_matrix(preds, targets, cfg.model.num_classes)
        Path(args.save_confusion).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_confusion, cm)
        logger.info(f"confusion matrix written to {args.save_confusion}")
    if args.save_per_class:
        acc = per_class_accuracy(preds, targets, cfg.model.num_classes)
        Path(args.save_per_class).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_per_class, "w", encoding="utf-8") as f:
            f.write("class,accuracy\n")
            for c, a in enumerate(acc):
                f.write(f"{c},{a:.4f}\n")
        logger.info(f"per-class accuracy written to {args.save_per_class}")

    print(json.dumps(result, indent=2))
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)

    model = build_model(cfg.model, cfg.data.seq_len).to(device)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, map_location=str(device))
    model.set_tau(cfg.model.tau_end)

    report = profile_model(
        model, device,
        seq_len=cfg.data.seq_len,
        num_joints=cfg.model.num_joints,
        num_persons=1,
        batch_size=cfg.train.batch_size,
        runs=args.runs,
        warmup=args.warmup,
        fp16=args.fp16,
    )
    if report.get("flops_G") is None:
        report["flops_G"] = "install fvcore to measure FLOPs (pip install fvcore)"
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text, encoding="utf-8")
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    logger = get_logger("mgdgt")

    _, test_loader = build_dataloaders(cfg.data, cfg.train, cfg.model.num_persons, args.mutual_only)
    model = build_model(cfg.model, cfg.data.seq_len).to(device)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, map_location=str(device))
    model.set_tau(cfg.model.tau_end)
    model.eval()

    edges, ious, saved = [], [], None
    for i, batch in enumerate(test_loader):
        if i >= args.num_batches:
            break
        x = batch["skeleton"].to(device)
        stats = model.graph_statistics(x)
        edges.append(stats["edges_per_frame"])
        ious.append(stats["iou_t_t1"])
        if saved is None and args.save_adjacency:
            saved = model(x, return_adjacency=True).adjacency.cpu().numpy()

    summary = {
        "edges_per_frame": float(np.mean(edges)) if edges else 0.0,
        "iou_t_t1": float(np.mean(ious)) if ious else 0.0,
        "batches": len(edges),
        "threshold": cfg.model.edge_threshold,
        "tau": cfg.model.tau_end,
        "seq_len": cfg.data.seq_len,
    }
    if saved is not None:
        Path(args.save_adjacency).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_adjacency, saved)
        logger.info(f"adjacency tensor written to {args.save_adjacency} with shape {saved.shape}")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Train briefly on synthetic sequences: a smoke test of the whole pipeline."""
    args.dataset = "synthetic"
    args.out_dir = args.out_dir or "runs/demo"
    cfg = config_from_args(args)
    cfg.data.num_workers = 0
    cfg.train.batch_size = args.batch_size or 8
    cfg.data.seq_len = args.seq_len or 24
    cfg.model.depth = args.depth or 2
    cfg.model.num_persons = 1
    cfg.train.lr = 1e-3
    cfg.train.log_interval = 0

    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    logger = get_logger("mgdgt")

    train_loader, test_loader = build_dataloaders(cfg.data, cfg.train, cfg.model.num_persons)
    model = build_model(cfg.model, cfg.data.seq_len).to(device)
    logger.info(f"demo on {device} | {count_parameters(model)/1e6:.2f} M parameters | "
                f"{len(train_loader.dataset)} synthetic sequences")

    best, _ = fit(model, train_loader, test_loader, cfg, device, logger)
    stats = model.graph_statistics(next(iter(test_loader))["skeleton"].to(device))
    print(json.dumps({"best_top1": best, "graph": stats}, indent=2))
    return 0


COMMANDS = {
    "train": cmd_train,
    "eval": cmd_eval,
    "profile": cmd_profile,
    "graph": cmd_graph,
    "demo": cmd_demo,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)
