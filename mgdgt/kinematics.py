"""Kinematic quantities of Section 3 of the paper.

Everything here is a pure tensor function, differentiable, and batched over
``(B, T, N, 3)`` skeleton sequences so that it can sit inside the model graph
rather than in the data loader.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .skeleton import (
    NTU_LIMB_ANGLES,
    NUM_LIMB_ANGLES,
    angle_participation,
)

EPS: float = 1e-8


def joint_velocity(pos: torch.Tensor, delta: torch.Tensor | float = 1.0) -> torch.Tensor:
    """Instantaneous velocity of Equation (3).

    ``v_i^(t) = (p_i^(t) - p_i^(t-1)) / delta`` for ``t = 2..T``, with
    ``v_i^(1) = 0``.

    Args:
        pos: ``(B, T, N, 3)`` joint positions.
        delta: temporal unit.  ``1.0`` gives displacement per resampled frame
            (the normalised scale of Equation 2, the paper's default); passing
            the per-sequence ``Delta t`` of Equation (1) as a ``(B,)`` tensor
            gives a velocity in metres per second.

    Returns:
        ``(B, T, N, 3)`` velocities.
    """
    diff = pos[:, 1:] - pos[:, :-1]
    vel = torch.cat([torch.zeros_like(pos[:, :1]), diff], dim=1)
    if torch.is_tensor(delta):
        delta = delta.to(vel.dtype).view(-1, 1, 1, 1).clamp_min(EPS)
    elif delta != 1.0:
        delta = float(delta)
    if not (isinstance(delta, float) and delta == 1.0):
        vel = vel / delta
    return vel


def sampling_interval(raw_length: torch.Tensor, target_length: int, fps: float = 30.0) -> torch.Tensor:
    """``Delta t = T_raw / (f_s (T - 1))`` of Equation (1)."""
    raw_length = raw_length.to(torch.float32)
    return raw_length / (fps * max(target_length - 1, 1))


def limb_angle_encoding(pos: torch.Tensor) -> torch.Tensor:
    """Fixed-length limb-angle descriptor ``a_i^(t)`` of Section 3.3.

    For every angle ``alpha = (j_a, j_b, j_c)`` the angle at the middle joint is
    encoded by its sine and cosine, which avoids the wrap-around discontinuity.
    The pair occupies the two entries reserved for ``alpha`` in the descriptor
    of each of the three participating joints and is zero for all other joints.

    Args:
        pos: ``(B, T, N, 3)`` joint positions.

    Returns:
        ``(B, T, N, 2U)`` encodings.
    """
    b, t, n, _ = pos.shape
    idx_a = torch.tensor([a for a, _, _ in NTU_LIMB_ANGLES], device=pos.device)
    idx_b = torch.tensor([bb for _, bb, _ in NTU_LIMB_ANGLES], device=pos.device)
    idx_c = torch.tensor([c for _, _, c in NTU_LIMB_ANGLES], device=pos.device)

    u = pos[:, :, idx_a] - pos[:, :, idx_b]          # (B, T, U, 3)
    w = pos[:, :, idx_c] - pos[:, :, idx_b]

    un = torch.linalg.vector_norm(u, dim=-1)
    wn = torch.linalg.vector_norm(w, dim=-1)
    denom = un * wn + EPS
    cos = ((u * w).sum(-1) / denom).clamp(-1.0, 1.0)  # (B, T, U)
    # sin from the cross-product magnitude, so that the pair (sin, cos) is a
    # point on the unit circle and is continuous across 0 and 2*pi.
    sin = (torch.linalg.cross(u, w, dim=-1).norm(dim=-1) / denom).clamp(-1.0, 1.0)

    mask = angle_participation(n).to(pos.device)      # (N, U)
    mask = mask.view(1, 1, n, NUM_LIMB_ANGLES, 1).to(pos.dtype)

    pair = torch.stack([sin, cos], dim=-1)            # (B, T, U, 2)
    pair = pair.unsqueeze(2).expand(b, t, n, NUM_LIMB_ANGLES, 2)
    enc = (pair * mask).reshape(b, t, n, 2 * NUM_LIMB_ANGLES)
    return enc


def kinematic_node_features(
    pos: torch.Tensor,
    vel: torch.Tensor,
    use_velocity: bool = True,
    use_limb_angles: bool = True,
) -> torch.Tensor:
    """Node descriptor ``x_i^(t) = [p ; v ; a]`` of Equation (7).

    The ablation switches zero the corresponding entries rather than removing
    them, so the descriptor keeps its dimension ``3 + 3 + 2U`` in every
    configuration (the leave-one-out protocol of the paper).

    Args:
        pos: ``(B, T, N, 3)`` positions.
        vel: ``(B, T, N, 3)`` velocities.

    Returns:
        ``(B, T, N, 3 + 3 + 2U)`` node features.
    """
    v = vel if use_velocity else torch.zeros_like(vel)
    if use_limb_angles:
        ang = limb_angle_encoding(pos)
    else:
        b, t, n, _ = pos.shape
        ang = pos.new_zeros(b, t, n, 2 * NUM_LIMB_ANGLES)
    return torch.cat([pos, v, ang], dim=-1)


def pairwise_motion_features(pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
    """Pairwise motion descriptor ``m_ij^(t)`` of Equations (5)-(6).

    ``m_ij = [ v_i ; v_j ; ||p_i - p_j||_2 ; cos(theta_ij) ]``, where
    ``cos(theta_ij)`` is the cosine similarity of the two velocity vectors.

    This is the tensor the paper identifies as the throughput bottleneck: it is
    materialised over all ``N^2`` joint pairs at each of the ``T`` frames.

    Args:
        pos: ``(B, T, N, 3)`` positions.
        vel: ``(B, T, N, 3)`` velocities.

    Returns:
        ``(B, T, N, N, 8)`` motion features.
    """
    b, t, n, _ = pos.shape
    vi = vel.unsqueeze(3).expand(b, t, n, n, 3)
    vj = vel.unsqueeze(2).expand(b, t, n, n, 3)

    dist = torch.cdist(pos.reshape(b * t, n, 3), pos.reshape(b * t, n, 3))
    dist = dist.reshape(b, t, n, n, 1)

    cos = F.cosine_similarity(vi, vj, dim=-1, eps=EPS).unsqueeze(-1)
    return torch.cat([vi, vj, dist, cos], dim=-1)
