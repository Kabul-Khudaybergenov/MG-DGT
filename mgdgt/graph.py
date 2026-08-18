"""Graph-construction modules (Section 3.2 and the controlled comparison).

``MotionGuidedGraph`` is the contribution of the paper: a per-frame adjacency
inferred from short-term motion through a differentiable edge predictor and
Gumbel-softmax sparsification.  The remaining classes reproduce the four
competing mechanisms of the controlled comparison so that all five can be run
inside an otherwise identical pipeline.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kinematics import pairwise_motion_features
from .skeleton import MOTION_FEATURE_DIM, physical_adjacency


def _sample_gumbel(shape, device, dtype, eps: float = 1e-20) -> torch.Tensor:
    u = torch.rand(shape, device=device, dtype=dtype)
    return -torch.log(-torch.log(u + eps) + eps)


def binary_concrete(logits: torch.Tensor, tau: float, hard: bool = False) -> torch.Tensor:
    """Two-category Gumbel-softmax of Equation (9).

    ``pi_1 = sigmoid(s / tau)``, ``pi_0 = 1 - pi_1``, and the relaxed sample is
    the softmax of ``(log pi + g) / tau`` over the two categories with i.i.d.
    ``Gumbel(0, 1)`` noise.  The result lies in ``[0, 1]``, is differentiable,
    and approaches a binary value as ``tau -> 0``.

    Args:
        logits: edge logits ``s_ij``.
        tau: temperature, annealed over training.
        hard: straight-through rounding to 0/1 in the forward pass.
    """
    tau = max(float(tau), 1e-6)
    p1 = torch.sigmoid(logits / tau).clamp(1e-7, 1 - 1e-7)
    log_pi = torch.stack([torch.log1p(-p1), torch.log(p1)], dim=-1)
    g = _sample_gumbel(log_pi.shape, log_pi.device, log_pi.dtype)
    y = F.softmax((log_pi + g) / tau, dim=-1)[..., 1]
    if hard:
        y = (y > 0.5).to(y.dtype) - y.detach() + y
    return y


class EdgePredictor(nn.Module):
    """MLP ``s_ij = MLP_phi(m_ij)`` of Equation (8)."""

    def __init__(self, in_dim: int = MOTION_FEATURE_DIM, hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        return self.net(m).squeeze(-1)


class MotionGuidedGraph(nn.Module):
    """Motion-guided dynamic graph construction (Section 3.2).

    For every frame the module builds the pairwise motion descriptors, maps them
    to edge logits, samples a relaxed adjacency with the binary Gumbel-softmax,
    and symmetrises it as ``A_ij = a_ij * a_ji`` with ``A_ii = 1``.

    At inference the edge probabilities ``p_ij = sigmoid(s_ij / tau)`` are
    thresholded at ``threshold`` instead of sampled.

    Args:
        hidden: width of the edge-predictor MLP.
        tau: current temperature; set by the annealing schedule during training.
        threshold: inference sparsification threshold.
        use_gumbel: when ``False`` the dense continuous adjacency is used
            directly (the "learned dense graph" ablation).
        hard: straight-through hard sampling during training.
    """

    def __init__(
        self,
        hidden: int = 64,
        tau: float = 1.0,
        threshold: float = 0.5,
        use_gumbel: bool = True,
        hard: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.edge_predictor = EdgePredictor(MOTION_FEATURE_DIM, hidden, dropout)
        self.threshold = threshold
        self.use_gumbel = use_gumbel
        self.hard = hard
        self.register_buffer("tau", torch.tensor(float(tau)), persistent=False)

    def set_tau(self, tau: float) -> None:
        self.tau.fill_(float(tau))

    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        """Return the per-frame adjacency of shape ``(B, T, N, N)``."""
        m = pairwise_motion_features(pos, vel)          # (B, T, N, N, 8)
        logits = self.edge_predictor(m)                 # (B, T, N, N)
        tau = float(self.tau)

        if not self.use_gumbel:
            a = torch.sigmoid(logits / tau)
        elif self.training:
            a = binary_concrete(logits, tau, hard=self.hard)
        else:
            p = torch.sigmoid(logits / tau)
            a = (p > self.threshold).to(p.dtype)

        adj = a * a.transpose(-1, -2)                   # symmetric by construction
        n = adj.shape[-1]
        eye = torch.eye(n, device=adj.device, dtype=adj.dtype)
        adj = adj * (1.0 - eye) + eye                   # unit self-loops
        return adj


class PhysicalGraph(nn.Module):
    """Fixed physical skeleton topology (fallback of the leave-one-out study)."""

    def __init__(self, num_joints: int = 25):
        super().__init__()
        self.register_buffer("adj", physical_adjacency(num_joints))

    def set_tau(self, tau: float) -> None:  # interface parity
        pass

    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        b, t = pos.shape[0], pos.shape[1]
        return self.adj.to(pos.dtype).expand(b, t, -1, -1)


class GlobalLearnedGraph(nn.Module):
    """A single adjacency optimised with the network (2s-AGCN style).

    One free parameter matrix shared by every frame and every sequence,
    symmetrised and squashed to ``[0, 1]``.
    """

    def __init__(self, num_joints: int = 25, init_from_physical: bool = True):
        super().__init__()
        init = physical_adjacency(num_joints) if init_from_physical else torch.zeros(num_joints, num_joints)
        self.weight = nn.Parameter(init * 2.0 - 1.0)

    def set_tau(self, tau: float) -> None:  # interface parity
        pass

    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = pos.shape
        a = torch.sigmoid(0.5 * (self.weight + self.weight.t()))
        eye = torch.eye(n, device=a.device, dtype=a.dtype)
        a = a * (1.0 - eye) + eye
        return a.to(pos.dtype).expand(b, t, -1, -1)


class ChannelRefinedGraph(nn.Module):
    """Channel-wise refined topology in the manner of CTR-GCN.

    A shared adjacency is refined by a correlation term computed from the frame
    features; the channel dimension is averaged so that the module exposes the
    same interface as the others.
    """

    def __init__(self, num_joints: int = 25, in_dim: int = 3, rel_dim: int = 16, alpha: float = 1.0):
        super().__init__()
        self.shared = nn.Parameter(physical_adjacency(num_joints) * 2.0 - 1.0)
        self.phi = nn.Linear(in_dim, rel_dim)
        self.psi = nn.Linear(in_dim, rel_dim)
        self.alpha = alpha

    def set_tau(self, tau: float) -> None:  # interface parity
        pass

    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = pos.shape
        q = self.phi(pos)                                             # (B, T, N, r)
        k = self.psi(pos)
        refine = torch.tanh(q.unsqueeze(3) - k.unsqueeze(2)).mean(-1)  # (B, T, N, N)
        base = torch.sigmoid(0.5 * (self.shared + self.shared.t()))
        a = torch.sigmoid(base.unsqueeze(0).unsqueeze(0) + self.alpha * refine)
        a = 0.5 * (a + a.transpose(-1, -2))
        eye = torch.eye(n, device=a.device, dtype=a.dtype)
        return a * (1.0 - eye) + eye


class SequenceActionalGraph(nn.Module):
    """Actional links inferred once per sequence (AS-GCN style).

    An auxiliary encoder summarises the whole sequence into a single adjacency
    that is then held constant across frames.  ``predict_future`` exposes the
    future-pose prediction head used by the auxiliary objective.
    """

    def __init__(self, num_joints: int = 25, hidden: int = 64, horizon: int = 1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(6, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden)
        )
        self.edge_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1)
        )
        self.future_head = nn.Linear(hidden, 3 * horizon)
        self.horizon = horizon
        self._embed: Optional[torch.Tensor] = None

    def set_tau(self, tau: float) -> None:  # interface parity
        pass

    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = pos.shape
        h = self.encoder(torch.cat([pos, vel], dim=-1)).mean(1)     # (B, N, H)
        self._embed = h
        pair = torch.cat(
            [h.unsqueeze(2).expand(b, n, n, h.shape[-1]),
             h.unsqueeze(1).expand(b, n, n, h.shape[-1])], dim=-1)
        a = torch.sigmoid(self.edge_head(pair).squeeze(-1))
        a = 0.5 * (a + a.transpose(-1, -2))
        eye = torch.eye(n, device=a.device, dtype=a.dtype)
        a = a * (1.0 - eye) + eye
        return a.unsqueeze(1).expand(b, t, n, n)

    def predict_future(self) -> Optional[torch.Tensor]:
        """Future-pose prediction of the auxiliary objective, ``(B, N, 3H)``."""
        return None if self._embed is None else self.future_head(self._embed)


GRAPH_REGISTRY = {
    "motion_guided": MotionGuidedGraph,
    "physical": PhysicalGraph,
    "global_learned": GlobalLearnedGraph,
    "channel_refined": ChannelRefinedGraph,
    "sequence_actional": SequenceActionalGraph,
}


def build_graph_module(name: str, num_joints: int = 25, **kwargs) -> nn.Module:
    """Instantiate one of the five graph-construction mechanisms by name."""
    if name not in GRAPH_REGISTRY:
        raise KeyError(f"unknown graph mechanism {name!r}; choose from {sorted(GRAPH_REGISTRY)}")
    cls = GRAPH_REGISTRY[name]
    if name == "motion_guided":
        return cls(**kwargs)
    return cls(num_joints=num_joints)
