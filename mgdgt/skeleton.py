"""Skeleton layout for the NTU RGB+D benchmarks.

The NTU RGB+D 60/120 datasets record ``N = 25`` body joints per person with a
Kinect v2 sensor.  This module fixes the joint indexing, the physical bone
connectivity ``E_phys`` used as the fallback topology in the ablations, and the
set of ``U = 14`` limb angles used by the kinematic node features of
Section 3.3 of the paper.

All indices in this module are 0-based; the NTU documentation numbers the same
joints from 1, so ``NTU_JOINT_NAMES[i]`` corresponds to NTU joint ``i + 1``.
"""

from __future__ import annotations

from typing import List, Tuple

NTU_JOINT_NAMES: List[str] = [
    "base of spine",       # 0
    "middle of spine",     # 1
    "neck",                # 2
    "head",                # 3
    "left shoulder",       # 4
    "left elbow",          # 5
    "left wrist",          # 6
    "left hand",           # 7
    "right shoulder",      # 8
    "right elbow",         # 9
    "right wrist",         # 10
    "right hand",          # 11
    "left hip",            # 12
    "left knee",           # 13
    "left ankle",          # 14
    "left foot",           # 15
    "right hip",           # 16
    "right knee",          # 17
    "right ankle",         # 18
    "right foot",          # 19
    "spine (shoulder centre)",  # 20
    "tip of left hand",    # 21
    "left thumb",          # 22
    "tip of right hand",   # 23
    "right thumb",         # 24
]

NUM_JOINTS: int = len(NTU_JOINT_NAMES)

#: Joint whose position in the first frame is moved to the origin
#: (Section 3.1, "middle of the spine").
CENTRE_JOINT: int = 1

#: Physical bone connectivity of the NTU skeleton, as undirected pairs.
NTU_BONES: List[Tuple[int, int]] = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22),
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]

#: The ``U = 14`` limb angles of Section 3.3.  Each entry ``(j_a, j_b, j_c)``
#: names three consecutive joints of the kinematic tree; the angle is formed at
#: the middle joint ``j_b`` between the vectors ``p_{j_a} - p_{j_b}`` and
#: ``p_{j_c} - p_{j_b}``.  All three joints are considered participants of the
#: angle and therefore receive its (sin, cos) pair in their node descriptor.
NTU_LIMB_ANGLES: List[Tuple[int, int, int]] = [
    (4, 5, 6),      # left elbow
    (8, 9, 10),     # right elbow
    (20, 4, 5),     # left shoulder
    (20, 8, 9),     # right shoulder
    (5, 6, 7),      # left wrist
    (9, 10, 11),    # right wrist
    (12, 13, 14),   # left knee
    (16, 17, 18),   # right knee
    (0, 12, 13),    # left hip
    (0, 16, 17),    # right hip
    (13, 14, 15),   # left ankle
    (17, 18, 19),   # right ankle
    (20, 2, 3),     # neck
    (0, 1, 20),     # spine
]

NUM_LIMB_ANGLES: int = len(NTU_LIMB_ANGLES)

#: Dimension of a kinematic node descriptor: 3 (position) + 3 (velocity)
#: + 2U (sin/cos of each limb angle).
NODE_FEATURE_DIM: int = 3 + 3 + 2 * NUM_LIMB_ANGLES

#: Dimension of a pairwise motion descriptor m_ij (Equation 5):
#: v_i (3) ; v_j (3) ; ||p_i - p_j|| (1) ; cos(theta_ij) (1).
MOTION_FEATURE_DIM: int = 8


def physical_adjacency(num_joints: int = NUM_JOINTS, self_loops: bool = True):
    """Return the binary physical adjacency ``A_phys`` as a float tensor."""
    import torch

    adj = torch.zeros(num_joints, num_joints, dtype=torch.float32)
    for i, j in NTU_BONES:
        if i < num_joints and j < num_joints:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    if self_loops:
        adj.fill_diagonal_(1.0)
    return adj


def angle_participation(num_joints: int = NUM_JOINTS):
    """Boolean mask ``(num_joints, U)``: which joints take part in which angle.

    Used to place the (sin, cos) pair of angle ``alpha`` in the slot reserved
    for it inside the descriptor of every joint that participates in it, and to
    leave zeros everywhere else.
    """
    import torch

    mask = torch.zeros(num_joints, NUM_LIMB_ANGLES, dtype=torch.bool)
    for a, (ja, jb, jc) in enumerate(NTU_LIMB_ANGLES):
        for j in (ja, jb, jc):
            if j < num_joints:
                mask[j, a] = True
    return mask
