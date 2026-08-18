"""Run the ablation and sensitivity studies of Section 4 of the paper.

Each study is a list of named configurations that differ from the operating
point in one respect.  The script trains each one under an identical schedule
and writes a results table.

Studies
-------
    components   progressive component ablation (Table 6)
    loo          leave-one-out removal from the full model (Table 7)
    closest      controlled comparison of graph mechanisms (Table 5)
    gat-depth    depth of the spatial graph attention encoder (Table 8)
    resampling   sequence length T and the velocity time scale (Table 9)
    graph-params Gumbel temperature and sparsification threshold (Table 10)
    arch         GAT heads H, Transformer layers L, sequence length T (Table 11)

Usage
-----
    python scripts/run_ablations.py --study loo --config configs/ntu60_xsub.yaml
    python scripts/run_ablations.py --study arch --seeds 3 --out results/arch.csv

Every run is a full training run, so a whole study takes as long as the number
of configurations it contains times the cost of one run; ``--dry-run`` prints
the configurations without training.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mgdgt.config import Config
from mgdgt.datasets import build_dataloaders
from mgdgt.engine import fit
from mgdgt.model import build_model, count_parameters
from mgdgt.utils import get_logger, resolve_device, set_seed

Variant = Tuple[str, Dict[str, object]]


def study_components() -> List[Variant]:
    """Progressive ablation: start from a bare Transformer and add one part."""
    return [
        ("baseline transformer", {"model.use_velocity": False, "model.use_limb_angles": False,
                                  "model.use_gat": False, "model.graph": "physical"}),
        ("+ velocity", {"model.use_limb_angles": False, "model.use_gat": False,
                        "model.graph": "physical"}),
        ("+ limb angles", {"model.use_gat": False, "model.graph": "physical"}),
        ("+ fixed physical graph (GAT)", {"model.graph": "physical"}),
        ("+ learned dense graph", {"model.use_gumbel": False}),
        ("+ Gumbel sparse graph", {}),
    ]


def study_leave_one_out() -> List[Variant]:
    """Remove exactly one component from the complete model."""
    return [
        ("full model", {}),
        ("w/o temporal transformer", {"model.use_transformer": False}),
        ("w/o graph attention encoder", {"model.use_gat": False}),
        ("w/o motion-guided dynamic graph", {"model.graph": "physical"}),
        ("w/o velocity in node features", {"model.use_velocity": False}),
        ("w/o limb-angle encodings", {"model.use_limb_angles": False}),
        ("w/o Gumbel sparsification", {"model.use_gumbel": False}),
    ]


def study_closest() -> List[Variant]:
    """Only the graph module differs; everything else is held fixed."""
    return [
        ("fixed physical skeleton", {"model.graph": "physical"}),
        ("globally learned adjacency (2s-AGCN style)", {"model.graph": "global_learned"}),
        ("channel-wise refined topology (CTR-GCN style)", {"model.graph": "channel_refined"}),
        ("actional links per sequence (AS-GCN style)", {"model.graph": "sequence_actional"}),
        ("motion-guided per-frame graph (proposed)", {"model.graph": "motion_guided"}),
    ]


def study_gat_depth() -> List[Variant]:
    return [(f"{d} GAT layer(s)", {"model.gat_layers": d}) for d in (1, 2, 3, 4)]


def study_resampling() -> List[Variant]:
    variants: List[Variant] = [
        (f"T={t}, normalised", {"data.seq_len": t, "data.time_scale": "normalised"})
        for t in (32, 48, 64, 80, 100)
    ]
    variants.append(("T=64, physical (m/s)", {"data.seq_len": 64, "data.time_scale": "physical"}))
    return variants


def study_graph_params() -> List[Variant]:
    variants = [(f"final tau={t}", {"model.tau_end": t}) for t in (1.0, 0.5, 0.2, 0.1, 0.05)]
    variants += [(f"threshold={t}", {"model.edge_threshold": t}) for t in (0.3, 0.4, 0.5, 0.6, 0.7)]
    return variants


def study_arch() -> List[Variant]:
    variants = [(f"H={h}", {"model.gat_heads": h}) for h in (1, 2, 4, 8, 16)]
    variants += [(f"L={l}", {"model.depth": l}) for l in (2, 4, 6, 8, 10, 12)]
    variants += [(f"T={t}", {"data.seq_len": t}) for t in (30, 36, 52, 64, 80, 100)]
    return variants


STUDIES = {
    "components": study_components,
    "loo": study_leave_one_out,
    "closest": study_closest,
    "gat-depth": study_gat_depth,
    "resampling": study_resampling,
    "graph-params": study_graph_params,
    "arch": study_arch,
}


def run_variant(base: Config, name: str, overrides: Dict[str, object], seed: int, tag: str) -> Dict[str, object]:
    cfg = Config.from_dict(base.to_dict())
    cfg.override(overrides)
    cfg.train.seed = seed
    cfg.train.out_dir = str(Path(base.train.out_dir) / tag / f"seed{seed}")

    set_seed(seed)
    device = resolve_device(cfg.train.device)
    logger = get_logger("mgdgt")
    logger.info(f"--- {name} (seed {seed}) ---")

    train_loader, test_loader = build_dataloaders(cfg.data, cfg.train, cfg.model.num_persons)
    model = build_model(cfg.model, cfg.data.seq_len).to(device)
    best, _ = fit(model, train_loader, test_loader, cfg, device, logger)

    return {
        "variant": name,
        "seed": seed,
        "top1": best,
        "params_M": count_parameters(model) / 1e6,
        "overrides": json.dumps(overrides),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True, choices=sorted(STUDIES))
    ap.add_argument("--config", default=str(ROOT / "configs" / "ntu60_xsub.yaml"))
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds per configuration")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="CSV file for the results table")
    ap.add_argument("--dry-run", action="store_true", help="list the configurations and exit")
    args = ap.parse_args(argv)

    base = Config.load(args.config)
    if args.data_path:
        base.data.data_path = args.data_path
    if args.epochs:
        base.train.epochs = args.epochs
    if args.device:
        base.train.device = args.device
    base.train.out_dir = str(Path(base.train.out_dir) / f"ablation_{args.study}")

    variants = STUDIES[args.study]()
    if args.dry_run:
        for name, ov in variants:
            print(f"{name:50s} {ov}")
        return 0

    rows: List[Dict[str, object]] = []
    for i, (name, overrides) in enumerate(variants):
        for seed in range(1, args.seeds + 1):
            rows.append(run_variant(base, name, overrides, seed, f"v{i:02d}"))

    # Aggregate over seeds, as the controlled comparison reports mean +- sd.
    print(f"\n{'variant':50s} {'top-1 (%)':>12s} {'params (M)':>11s}")
    summary: Dict[str, List[float]] = {}
    for row in rows:
        summary.setdefault(str(row["variant"]), []).append(float(row["top1"]))
    for name, values in summary.items():
        mean = sum(values) / len(values)
        if len(values) > 1:
            sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            cell = f"{mean:.2f} +- {sd:.2f}"
        else:
            cell = f"{mean:.2f}"
        params = next(r["params_M"] for r in rows if r["variant"] == name)
        print(f"{name:50s} {cell:>12s} {params:11.2f}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["variant", "seed", "top1", "params_M", "overrides"])
            for r in rows:
                writer.writerow([r["variant"], r["seed"], f"{float(r['top1']):.4f}",
                                 f"{float(r['params_M']):.4f}", r["overrides"]])
        print(f"\nresults written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
