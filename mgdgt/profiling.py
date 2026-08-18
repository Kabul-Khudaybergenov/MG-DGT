"""Complexity and runtime measurement (Sections 4.8 and its deployment part).

Reproduces the protocol stated in the paper: FLOPs are counted with an
automated profiler over the full inference pipeline including per-frame edge
prediction; latency and throughput are medians over 200 timed runs following
50 warm-up runs, with explicit device synchronisation; peak memory comes from
the allocator statistics.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import torch

from .kinematics import joint_velocity, kinematic_node_features
from .model import MGDGT, count_parameters


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure_latency(
    model: MGDGT,
    device: torch.device,
    batch_size: int = 1,
    seq_len: int = 64,
    num_joints: int = 25,
    num_persons: int = 1,
    runs: int = 200,
    warmup: int = 50,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, float]:
    """Median end-to-end latency and the derived throughput.

    Returns milliseconds per forward pass (``median_ms``, plus the p10/p90
    quantiles for spread) and sequences per second.
    """
    model = model.to(device=device, dtype=dtype).eval()
    x = torch.randn(batch_size, num_persons, seq_len, num_joints, 3, device=device, dtype=dtype)

    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        _sync(device)

        times: List[float] = []
        for _ in range(runs):
            _sync(device)
            t0 = time.perf_counter()
            model(x)
            _sync(device)
            times.append((time.perf_counter() - t0) * 1e3)

    t = torch.tensor(times)
    median = float(t.median())
    return {
        "median_ms": median,
        "p10_ms": float(t.quantile(0.1)),
        "p90_ms": float(t.quantile(0.9)),
        "throughput_seq_per_s": batch_size * 1000.0 / max(median, 1e-9),
        "batch_size": batch_size,
    }


def measure_stage_latency(
    model: MGDGT,
    device: torch.device,
    seq_len: int = 64,
    num_joints: int = 25,
    runs: int = 200,
    warmup: int = 50,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, float]:
    """Per-stage breakdown of the single-sequence latency.

    The four stages match the breakdown reported in the paper: preprocessing,
    pairwise motion features and edge prediction, the graph attention encoder,
    and the temporal Transformer with the classifier.
    """
    model = model.to(device=device, dtype=dtype).eval()
    x = torch.randn(1, seq_len, num_joints, 3, device=device, dtype=dtype)

    def timed(fn) -> float:
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            _sync(device)
            times = []
            for _ in range(runs):
                _sync(device)
                t0 = time.perf_counter()
                fn()
                _sync(device)
                times.append((time.perf_counter() - t0) * 1e3)
        return float(torch.tensor(times).median())

    with torch.no_grad():
        vel = joint_velocity(x)
        adj = model.graph(x, vel)
        feats = kinematic_node_features(x, vel, model.cfg.use_velocity, model.cfg.use_limb_angles)
        if model.spatial is not None:
            h = model.spatial(feats, adj)
        else:
            h = model.no_gat_proj(feats)
        frames = h.reshape(1, seq_len, -1)

    t_pre = timed(lambda: kinematic_node_features(x, joint_velocity(x), model.cfg.use_velocity, model.cfg.use_limb_angles))
    t_graph = timed(lambda: model.graph(x, vel))
    t_gat = timed(lambda: (model.spatial(feats, adj) if model.spatial is not None else model.no_gat_proj(feats)))
    t_tmp = timed(lambda: model.classifier(model.temporal(frames) if model.temporal is not None
                                           else model.pool_proj(frames).mean(1)))

    total = t_pre + t_graph + t_gat + t_tmp
    stages = {
        "preprocessing_ms": t_pre,
        "motion_and_edges_ms": t_graph,
        "graph_attention_ms": t_gat,
        "transformer_and_classifier_ms": t_tmp,
        "sum_ms": total,
    }
    stages.update({f"{k[:-3]}_pct": 100.0 * v / max(total, 1e-9) for k, v in list(stages.items()) if k != "sum_ms"})
    return stages


def measure_peak_memory(
    model: MGDGT,
    device: torch.device,
    batch_size: int = 32,
    seq_len: int = 64,
    num_joints: int = 25,
    num_persons: int = 1,
    dtype: torch.dtype = torch.float32,
) -> Optional[float]:
    """Peak allocated memory in GB during inference, or ``None`` on CPU."""
    if device.type != "cuda":
        return None
    model = model.to(device=device, dtype=dtype).eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randn(batch_size, num_persons, seq_len, num_joints, 3, device=device, dtype=dtype)
    with torch.no_grad():
        model(x)
    _sync(device)
    return torch.cuda.max_memory_allocated(device) / (1024 ** 3)


def measure_flops(
    model: MGDGT,
    device: torch.device,
    seq_len: int = 64,
    num_joints: int = 25,
    num_persons: int = 1,
) -> Optional[float]:
    """Multiply-accumulate operations per sequence, in G, measured with fvcore.

    Returns ``None`` when fvcore is not installed.  The count covers the full
    inference pipeline, per-frame edge prediction included, and follows the
    convention of the cited baselines in reporting multiply-accumulates.
    """
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        return None

    model = model.to(device).eval()
    x = torch.randn(1, num_persons, seq_len, num_joints, 3, device=device)
    analysis = FlopCountAnalysis(model, (x,))
    analysis.unsupported_ops_warnings(False)
    analysis.uncalled_modules_warnings(False)
    return analysis.total() / 1e9


def profile_model(
    model: MGDGT,
    device: torch.device,
    seq_len: int = 64,
    num_joints: int = 25,
    num_persons: int = 1,
    batch_size: int = 32,
    runs: int = 200,
    warmup: int = 50,
    fp16: bool = False,
    stages: bool = True,
) -> Dict[str, object]:
    """Collect every complexity figure the paper reports for the model."""
    dtype = torch.float16 if fp16 and device.type == "cuda" else torch.float32
    report: Dict[str, object] = {
        "params_M": count_parameters(model) / 1e6,
        "precision": "fp16" if dtype == torch.float16 else "fp32",
        "device": str(device),
        "seq_len": seq_len,
        "num_persons": num_persons,
    }
    report["flops_G"] = measure_flops(model, device, seq_len, num_joints, num_persons)
    report["latency_bs1"] = measure_latency(
        model, device, 1, seq_len, num_joints, num_persons, runs, warmup, dtype
    )
    report["batched"] = measure_latency(
        model, device, batch_size, seq_len, num_joints, num_persons, max(runs // 4, 20), max(warmup // 5, 5), dtype
    )
    report["peak_memory_GB"] = measure_peak_memory(model, device, batch_size, seq_len, num_joints, num_persons, dtype)
    if stages:
        report["stage_breakdown"] = measure_stage_latency(
            model, device, seq_len, num_joints, max(runs // 4, 20), max(warmup // 5, 5), dtype
        )
    return report
