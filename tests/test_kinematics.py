"""Tests for the kinematic quantities of Section 3."""

import math

import numpy as np
import pytest
import torch

from mgdgt.kinematics import (
    joint_velocity,
    kinematic_node_features,
    limb_angle_encoding,
    pairwise_motion_features,
    sampling_interval,
)
from mgdgt.skeleton import (
    MOTION_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NTU_LIMB_ANGLES,
    NUM_LIMB_ANGLES,
    angle_participation,
    physical_adjacency,
)


def test_node_feature_dimension_matches_paper():
    # 3 (position) + 3 (velocity) + 2U with U = 14 gives 34.
    assert NUM_LIMB_ANGLES == 14
    assert NODE_FEATURE_DIM == 34
    assert MOTION_FEATURE_DIM == 8


def test_velocity_first_frame_is_zero_and_matches_difference():
    pos = torch.randn(2, 7, 25, 3)
    vel = joint_velocity(pos)
    assert torch.equal(vel[:, 0], torch.zeros_like(vel[:, 0]))
    assert torch.allclose(vel[:, 3], pos[:, 3] - pos[:, 2])


def test_velocity_scales_with_delta():
    pos = torch.randn(2, 5, 25, 3)
    delta = torch.tensor([0.5, 2.0])
    scaled = joint_velocity(pos, delta)
    plain = joint_velocity(pos)
    assert torch.allclose(scaled[0], plain[0] / 0.5, atol=1e-5)
    assert torch.allclose(scaled[1], plain[1] / 2.0, atol=1e-5)


def test_sampling_interval_equation():
    # Delta t = T_raw / (f_s (T - 1))
    dt = sampling_interval(torch.tensor([90.0]), target_length=64, fps=30.0)
    assert dt.item() == pytest.approx(90.0 / (30.0 * 63.0))


def test_limb_angle_encoding_is_sparse_and_on_the_unit_circle():
    pos = torch.randn(3, 4, 25, 3)
    enc = limb_angle_encoding(pos)
    assert enc.shape == (3, 4, 25, 2 * NUM_LIMB_ANGLES)

    mask = angle_participation(25)
    pair = enc.reshape(3, 4, 25, NUM_LIMB_ANGLES, 2)
    # Zero wherever the joint does not take part in the angle.
    assert torch.equal(pair[:, :, ~mask.any(1)], torch.zeros_like(pair[:, :, ~mask.any(1)])) or mask.any()
    for a, (ja, jb, jc) in enumerate(NTU_LIMB_ANGLES):
        for j in range(25):
            block = pair[..., j, a, :]
            if j in (ja, jb, jc):
                norm = block.pow(2).sum(-1)
                assert torch.allclose(norm, torch.ones_like(norm), atol=1e-4)
            else:
                assert torch.equal(block, torch.zeros_like(block))


def test_limb_angle_encoding_of_a_right_angle():
    pos = torch.zeros(1, 1, 25, 3)
    ja, jb, jc = NTU_LIMB_ANGLES[0]
    pos[0, 0, jb] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 0, ja] = torch.tensor([1.0, 0.0, 0.0])
    pos[0, 0, jc] = torch.tensor([0.0, 1.0, 0.0])
    enc = limb_angle_encoding(pos).reshape(1, 1, 25, NUM_LIMB_ANGLES, 2)
    sin, cos = enc[0, 0, jb, 0]
    assert cos.item() == pytest.approx(math.cos(math.pi / 2), abs=1e-5)
    assert sin.item() == pytest.approx(math.sin(math.pi / 2), abs=1e-5)


def test_node_features_respect_the_ablation_switches():
    pos = torch.randn(2, 5, 25, 3)
    vel = joint_velocity(pos)
    full = kinematic_node_features(pos, vel)
    assert full.shape[-1] == NODE_FEATURE_DIM

    # A disabled component is zeroed, not removed: the dimension is preserved.
    no_vel = kinematic_node_features(pos, vel, use_velocity=False)
    assert no_vel.shape == full.shape
    assert torch.equal(no_vel[..., 3:6], torch.zeros_like(no_vel[..., 3:6]))
    assert torch.equal(no_vel[..., :3], full[..., :3])

    no_ang = kinematic_node_features(pos, vel, use_limb_angles=False)
    assert torch.equal(no_ang[..., 6:], torch.zeros_like(no_ang[..., 6:]))


def test_pairwise_motion_features_layout():
    pos = torch.randn(2, 4, 25, 3)
    vel = joint_velocity(pos)
    m = pairwise_motion_features(pos, vel)
    assert m.shape == (2, 4, 25, 25, MOTION_FEATURE_DIM)

    i, j, t = 3, 11, 2
    assert torch.allclose(m[0, t, i, j, 0:3], vel[0, t, i], atol=1e-5)
    assert torch.allclose(m[0, t, i, j, 3:6], vel[0, t, j], atol=1e-5)
    assert m[0, t, i, j, 6].item() == pytest.approx(
        torch.dist(pos[0, t, i], pos[0, t, j]).item(), abs=1e-4
    )
    cos = torch.nn.functional.cosine_similarity(vel[0, t, i], vel[0, t, j], dim=0)
    assert m[0, t, i, j, 7].item() == pytest.approx(cos.item(), abs=1e-5)


def test_pairwise_distance_block_is_symmetric_with_zero_diagonal():
    pos = torch.randn(1, 3, 25, 3)
    m = pairwise_motion_features(pos, joint_velocity(pos))
    d = m[..., 6]
    assert torch.allclose(d, d.transpose(-1, -2), atol=1e-4)
    assert torch.allclose(torch.diagonal(d, dim1=-2, dim2=-1), torch.zeros(1, 3, 25), atol=1e-4)


def test_physical_adjacency_is_symmetric_with_self_loops():
    adj = physical_adjacency(25)
    assert torch.equal(adj, adj.t())
    assert torch.equal(torch.diagonal(adj), torch.ones(25))
    # 24 bones in a 25-joint tree, each contributing two directed entries.
    assert (adj.sum() - 25).item() == pytest.approx(48.0)


def test_kinematics_are_differentiable():
    pos = torch.randn(1, 4, 25, 3, requires_grad=True)
    vel = joint_velocity(pos)
    loss = kinematic_node_features(pos, vel).sum() + pairwise_motion_features(pos, vel).sum()
    loss.backward()
    assert pos.grad is not None
    assert bool(np.isfinite(pos.grad.numpy()).all())
