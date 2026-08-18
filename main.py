"""Command-line entry point for MG-DGT.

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

The implementation lives in ``mgdgt.cli``; this file only makes the package
importable when the repository is run from a checkout rather than installed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mgdgt.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
