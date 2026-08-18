"""The Motion-Guided Dynamic Graph Transformer (MG-DGT).

Full model of Section 3: motion-guided dynamic graph construction, kinematic
node features, an adjacency-gated graph attention encoder, a temporal
Transformer with a ``[CLS]`` token, and an MLP classifier, trained end to end
from action labels alone.

Input tensors are ``(B, M, T, N, 3)``, where ``M`` is the number of performers;
single-person sequences simply have ``M = 1`` or a zeroed second skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import ModelConfig
from .gat import SpatialGraphEncoder
from .graph import build_graph_module
from .kinematics import joint_velocity, kinematic_node_features
from .skeleton import NODE_FEATURE_DIM
from .transformer import MLPClassifier, TemporalTransformer


@dataclass
class MGDGTOutput:
    """Model output.

    Attributes:
        logits: ``(B, C)`` class scores.
        adjacency: ``(B, M, T, N, N)`` learned adjacency, kept only when
            ``return_adjacency`` is requested (used by the graph analysis and by
            the edge-density / IoU statistics of the resampling study).
    """

    logits: torch.Tensor
    adjacency: Optional[torch.Tensor] = None


class MGDGT(nn.Module):
    """Motion-Guided Dynamic Graph Transformer.

    Args:
        cfg: :class:`~mgdgt.config.ModelConfig` describing the architecture and
            the ablation switches.
        max_len: capacity of the positional embedding table; must be at least
            the sequence length ``T``.
    """

    def __init__(self, cfg: ModelConfig | None = None, max_len: int = 128):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg

        self.graph = build_graph_module(
            cfg.graph,
            num_joints=cfg.num_joints,
            hidden=cfg.edge_hidden,
            tau=cfg.tau_start,
            threshold=cfg.edge_threshold,
            use_gumbel=cfg.use_gumbel,
            hard=cfg.hard_gumbel,
        )

        if cfg.use_gat:
            self.spatial = SpatialGraphEncoder(
                in_dim=NODE_FEATURE_DIM,
                out_dim=cfg.gat_out_dim,
                heads=cfg.gat_heads,
                num_layers=cfg.gat_layers,
                dropout=cfg.dropout,
                concat_hidden=cfg.gat_concat_hidden,
            )
            frame_dim = cfg.num_joints * cfg.gat_out_dim
        else:
            # Leave-one-out fallback: flatten and project the joint features
            # directly, so the temporal encoder still receives a frame
            # descriptor of the same size.
            self.spatial = None
            self.no_gat_proj = nn.Linear(NODE_FEATURE_DIM, cfg.gat_out_dim)
            frame_dim = cfg.num_joints * cfg.gat_out_dim

        if cfg.use_transformer:
            self.temporal = TemporalTransformer(
                in_dim=frame_dim,
                dim=cfg.embed_dim,
                depth=cfg.depth,
                heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                dropout=cfg.dropout,
                max_len=max_len,
            )
        else:
            # Leave-one-out fallback: average pooling over frames.
            self.temporal = None
            self.pool_proj = nn.Linear(frame_dim, cfg.embed_dim)

        self.classifier = MLPClassifier(cfg.embed_dim, cfg.num_classes, dropout=cfg.dropout)

    # ------------------------------------------------------------------
    # temperature schedule

    def set_tau(self, tau: float) -> None:
        """Set the Gumbel-softmax temperature (annealed 1.0 -> 0.1 in training)."""
        self.graph.set_tau(tau)

    @property
    def tau(self) -> float:
        t = getattr(self.graph, "tau", None)
        return float(t) if t is not None else float("nan")

    # ------------------------------------------------------------------

    def encode_person(self, pos: torch.Tensor, delta: torch.Tensor | float = 1.0):
        """Encode one performer into a sequence of frame descriptors.

        Args:
            pos: ``(B, T, N, 3)`` joint positions of a single skeleton.
            delta: temporal unit of Equation (3).

        Returns:
            ``(frames, adjacency)`` with ``frames`` of shape ``(B, T, N*d_out)``
            and ``adjacency`` of shape ``(B, T, N, N)``.
        """
        vel = joint_velocity(pos, delta)
        adj = self.graph(pos, vel)
        x = kinematic_node_features(
            pos, vel, use_velocity=self.cfg.use_velocity, use_limb_angles=self.cfg.use_limb_angles
        )
        if self.spatial is not None:
            h = self.spatial(x, adj)
        else:
            h = self.no_gat_proj(x)
        b, t, n, d = h.shape
        return h.reshape(b, t, n * d), adj

    def forward(
        self,
        x: torch.Tensor,
        delta: torch.Tensor | float = 1.0,
        return_adjacency: bool = False,
    ) -> MGDGTOutput:
        """Args:
            x: ``(B, M, T, N, 3)`` or ``(B, T, N, 3)`` joint coordinates.
            delta: temporal unit; ``1.0`` for the normalised scale or a ``(B,)``
                tensor of per-sequence ``Delta t`` for the physical scale.
            return_adjacency: also return the learned per-frame adjacency.
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)
        b, m, t, n, _ = x.shape

        frames, adjs = [], []
        limit = 1 if self.cfg.person_fusion == "primary" else m
        for p in range(limit):
            f, a = self.encode_person(x[:, p], delta)
            frames.append(f)
            if return_adjacency:
                adjs.append(a)

        if len(frames) == 1:
            fused = frames[0]
        else:
            stacked = torch.stack(frames, dim=0)
            # Order-independent aggregation of the two performers.
            fused = stacked.amax(0) if self.cfg.person_fusion == "max" else stacked.mean(0)

        if self.temporal is not None:
            z = self.temporal(fused)
        else:
            z = self.pool_proj(fused).mean(dim=1)

        logits = self.classifier(z)
        adj = torch.stack(adjs, dim=1) if return_adjacency else None
        return MGDGTOutput(logits=logits, adjacency=adj)

    # ------------------------------------------------------------------

    @torch.no_grad()
    def graph_statistics(self, x: torch.Tensor, delta: torch.Tensor | float = 1.0) -> Dict[str, float]:
        """Mean active edges per frame and frame-to-frame adjacency IoU.

        These are the two diagnostics of the resampling study: ``|E|`` counts
        the off-diagonal edges that survive sparsification, and ``IoU_{t,t+1}``
        measures how quickly the learned topology is redrawn.
        """
        was_training = self.training
        self.eval()
        adj = self.forward(x, delta, return_adjacency=True).adjacency
        self.train(was_training)
        if adj is None:  # pragma: no cover - defensive
            return {}

        binary = (adj > 0.5).float()
        n = binary.shape[-1]
        eye = torch.eye(n, device=binary.device)
        off = binary * (1.0 - eye)
        # An undirected edge is counted once.
        edges = off.sum((-1, -2)).mean().item() / 2.0

        a, b_ = off[:, :, :-1], off[:, :, 1:]
        inter = (a * b_).sum((-1, -2))
        union = ((a + b_) > 0).float().sum((-1, -2)).clamp_min(1.0)
        return {"edges_per_frame": edges, "iou_t_t1": (inter / union).mean().item()}


def build_model(cfg: ModelConfig | None = None, seq_len: int = 64) -> MGDGT:
    """Construct :class:`MGDGT` with a positional table large enough for ``T``."""
    return MGDGT(cfg, max_len=max(seq_len + 8, 72))


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Total number of (trainable) parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
