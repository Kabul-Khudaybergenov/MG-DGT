"""NTU RGB+D 60 / 120 datasets and their official evaluation protocols.

The loader expects the archive produced by ``scripts/preprocess_ntu.py``, which
converts the raw ``.skeleton`` files into

    data     (S, M, T_raw, N, 3)  float32/float16, zero-padded along T_raw
    length   (S,)                 int32, the true number of frames
    label    (S,)                 int64, 0-based class index
    subject  (S,)                 int16
    camera   (S,)                 int16
    setup    (S,)                 int16

Two on-disk layouts are accepted.  A single ``.npz`` holding every array is
convenient for NTU RGB+D 60, whereas a *directory* containing ``data.npy`` and
``meta.npz`` is preferable for NTU RGB+D 120, whose skeleton tensor runs to tens
of gigabytes: ``data.npy`` is then memory-mapped instead of read into RAM.

Preprocessing (Section 3.1) is applied here: the coordinates are translated so
that the middle-of-the-spine joint of the first frame is the origin, and the
sequence is resampled to ``T`` frames by linear interpolation or uniform
downsampling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..skeleton import CENTRE_JOINT, NUM_JOINTS

#: Training subjects of the NTU RGB+D 60 Cross-Subject protocol.
NTU60_XSUB_TRAIN = (
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38,
)

#: Training cameras of the NTU RGB+D 60 Cross-View protocol.
NTU60_XVIEW_TRAIN = (2, 3)

#: Training subjects of the NTU RGB+D 120 Cross-Subject protocol.
NTU120_XSUB_TRAIN = (
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38,
    45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78, 80, 81,
    82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
)

NUM_CLASSES: Dict[str, int] = {"ntu60": 60, "ntu120": 120}
VALID_SPLITS: Dict[str, Tuple[str, ...]] = {"ntu60": ("xsub", "xview"), "ntu120": ("xsub", "xset")}

#: NTU RGB+D 120 mutual-action classes (two performers), as 0-based labels:
#: A050-A060 and A106-A120.
MUTUAL_CLASSES = tuple(range(49, 60)) + tuple(range(105, 120))


def resample_sequence(seq: np.ndarray, target: int) -> np.ndarray:
    """Resample ``(L, ...)`` to ``target`` frames.

    Shorter sequences are extended by linear interpolation and longer ones are
    uniformly downsampled, as in Section 3.1.
    """
    length = seq.shape[0]
    if length == target:
        return seq
    if length == 0:
        return np.zeros((target,) + seq.shape[1:], dtype=seq.dtype)
    if length == 1:
        return np.repeat(seq, target, axis=0)
    if length > target:
        idx = np.linspace(0, length - 1, target).round().astype(np.int64)
        return seq[idx]
    grid = np.linspace(0, length - 1, target)
    lo = np.floor(grid).astype(np.int64)
    hi = np.minimum(lo + 1, length - 1)
    w = (grid - lo).reshape((-1,) + (1,) * (seq.ndim - 1)).astype(seq.dtype)
    return seq[lo] * (1 - w) + seq[hi] * w


def centre_skeleton(seq: np.ndarray, joint: int = CENTRE_JOINT) -> np.ndarray:
    """Translate so that ``joint`` of the first valid frame becomes the origin.

    The same translation is applied to every performer, which preserves their
    relative position in mutual actions.

    Args:
        seq: ``(M, L, N, 3)`` coordinates.
    """
    valid = np.abs(seq[0]).sum((1, 2)) > 0
    first = int(np.argmax(valid)) if valid.any() else 0
    origin = seq[0, first, joint]
    mask = (np.abs(seq).sum(-1, keepdims=True) > 0).astype(seq.dtype)
    return (seq - origin) * mask


class NTUSkeletonDataset(Dataset):
    """NTU RGB+D 60/120 skeleton sequences under one official protocol.

    Args:
        path: ``.npz`` archive, or a directory holding ``data.npy`` and
            ``meta.npz``, as written by ``scripts/preprocess_ntu.py``.
        dataset: ``"ntu60"`` or ``"ntu120"``.
        split: ``"xsub"``, ``"xview"`` (NTU 60) or ``"xset"`` (NTU 120).
        subset: ``"train"`` or ``"test"``.
        seq_len: target length ``T``.
        num_persons: number of performers kept per sample.
        time_scale: ``"normalised"`` for ``delta = 1``, or ``"physical"`` for
            ``delta = Delta t`` of Equation (1).
        mutual_only: restrict to the mutual-action classes (Table 12).
    """

    def __init__(
        self,
        path: str | Path,
        dataset: str = "ntu60",
        split: str = "xsub",
        subset: str = "train",
        seq_len: int = 64,
        num_persons: int = 2,
        time_scale: str = "normalised",
        fps: float = 30.0,
        centre_joint: int = CENTRE_JOINT,
        mutual_only: bool = False,
    ):
        super().__init__()
        dataset = dataset.lower()
        split = split.lower()
        if dataset not in VALID_SPLITS:
            raise ValueError(f"dataset must be one of {sorted(VALID_SPLITS)}, got {dataset!r}")
        if split not in VALID_SPLITS[dataset]:
            raise ValueError(f"split for {dataset} must be one of {VALID_SPLITS[dataset]}, got {split!r}")
        if subset not in {"train", "test"}:
            raise ValueError(f"subset must be 'train' or 'test', got {subset!r}")

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run scripts/preprocess_ntu.py to build it from the raw "
                f"NTU .skeleton files (see README, 'Dataset preparation')."
            )

        if path.is_dir():
            # Large archives: memory-map the skeleton tensor.
            self.data = np.load(path / "data.npy", mmap_mode="r")
            meta_file = path / "meta.npz"
            with np.load(meta_file, allow_pickle=False) as z:
                meta = {k: z[k] for k in ("length", "label", "subject", "camera", "setup")}
        else:
            with np.load(path, allow_pickle=False) as z:
                self.data = z["data"]
                meta = {k: z[k] for k in ("length", "label", "subject", "camera", "setup")}

        self.length = meta["length"].astype(np.int64)
        self.label = meta["label"].astype(np.int64)
        subject = meta["subject"].astype(np.int64)
        camera = meta["camera"].astype(np.int64)
        setup = meta["setup"].astype(np.int64)

        keep = self._protocol_mask(dataset, split, subset, subject, camera, setup)
        if mutual_only:
            keep &= np.isin(self.label, np.asarray(MUTUAL_CLASSES))
        self.index = np.flatnonzero(keep)

        self.seq_len = seq_len
        self.num_persons = num_persons
        self.time_scale = time_scale
        self.fps = fps
        self.centre_joint = centre_joint
        self.num_classes = NUM_CLASSES[dataset]

    @staticmethod
    def _protocol_mask(dataset, split, subset, subject, camera, setup) -> np.ndarray:
        if split == "xsub":
            train_ids = NTU60_XSUB_TRAIN if dataset == "ntu60" else NTU120_XSUB_TRAIN
            is_train = np.isin(subject, np.asarray(train_ids))
        elif split == "xview":
            is_train = np.isin(camera, np.asarray(NTU60_XVIEW_TRAIN))
        else:  # xset: even-numbered setups are used for training
            is_train = (setup % 2) == 0
        return is_train if subset == "train" else ~is_train

    def __len__(self) -> int:
        return int(self.index.size)

    def __getitem__(self, i: int):
        j = int(self.index[i])
        raw_len = int(self.length[j])
        seq = np.asarray(self.data[j][:, :raw_len], dtype=np.float32)   # (M, L, N, 3)

        seq = centre_skeleton(seq, self.centre_joint)
        seq = np.stack([resample_sequence(seq[m], self.seq_len) for m in range(seq.shape[0])], axis=0)

        m = seq.shape[0]
        if m < self.num_persons:
            pad = np.zeros((self.num_persons - m,) + seq.shape[1:], dtype=seq.dtype)
            seq = np.concatenate([seq, pad], axis=0)
        seq = seq[: self.num_persons]

        if self.time_scale == "physical":
            delta = raw_len / (self.fps * max(self.seq_len - 1, 1))
        else:
            delta = 1.0

        return {
            "skeleton": torch.from_numpy(np.ascontiguousarray(seq)),
            "label": torch.tensor(int(self.label[j]), dtype=torch.long),
            "delta": torch.tensor(float(delta), dtype=torch.float32),
            "index": torch.tensor(j, dtype=torch.long),
        }


class SyntheticSkeletonDataset(Dataset):
    """Synthetic sequences for smoke tests, CI, and profiling.

    Each class is a random but reproducible mixture of sinusoidal joint
    trajectories, so a model can overfit it and the whole pipeline can be
    exercised without the NTU archives.

    The class prototypes are drawn from ``class_seed`` and are therefore shared
    by the train and test instances; ``seed`` controls only which labels are
    drawn and the per-sample noise, so the two subsets are different samples of
    the same distribution.
    """

    def __init__(
        self,
        num_samples: int = 256,
        num_classes: int = 10,
        seq_len: int = 64,
        num_joints: int = NUM_JOINTS,
        num_persons: int = 1,
        seed: int = 0,
        noise: float = 0.05,
        class_seed: int = 12345,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.seq_len = seq_len
        self.num_joints = num_joints
        self.num_persons = num_persons
        self.noise = noise

        proto = np.random.default_rng(class_seed)
        self.base = proto.normal(scale=0.3, size=(num_classes, num_joints, 3)).astype(np.float32)
        self.freq = proto.uniform(0.5, 3.0, size=(num_classes, num_joints, 3)).astype(np.float32)
        self.phase = proto.uniform(0, 2 * np.pi, size=(num_classes, num_joints, 3)).astype(np.float32)

        self.labels = np.random.default_rng(seed).integers(0, num_classes, size=num_samples)
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, i: int):
        c = int(self.labels[i])
        rng = np.random.default_rng(self.seed * 100003 + i)
        t = np.linspace(0.0, 1.0, self.seq_len, dtype=np.float32).reshape(-1, 1, 1)
        traj = self.base[c] + 0.2 * np.sin(2 * np.pi * self.freq[c] * t + self.phase[c])
        traj = traj + rng.normal(scale=self.noise, size=traj.shape).astype(np.float32)
        traj = traj - traj[0:1, CENTRE_JOINT: CENTRE_JOINT + 1]
        seq = np.repeat(traj[None], self.num_persons, axis=0).astype(np.float32)
        return {
            "skeleton": torch.from_numpy(seq),
            "label": torch.tensor(c, dtype=torch.long),
            "delta": torch.tensor(1.0, dtype=torch.float32),
            "index": torch.tensor(i, dtype=torch.long),
        }
