"""Tests for preprocessing, the datasets, the protocols, and the training loop."""

import numpy as np
import pytest
import torch

from mgdgt.config import Config
from mgdgt.datasets import (
    NTUSkeletonDataset,
    SyntheticSkeletonDataset,
    build_dataloaders,
    centre_skeleton,
    resample_sequence,
)
from mgdgt.datasets.ntu import NTU60_XSUB_TRAIN, NTU60_XVIEW_TRAIN, NTU120_XSUB_TRAIN
from mgdgt.engine import evaluate, fit
from mgdgt.metrics import confusion_matrix, mean_class_accuracy, per_class_accuracy, topk_accuracy
from mgdgt.model import build_model
from mgdgt.utils import resolve_device, set_seed


# ----------------------------------------------------------------- preprocessing


@pytest.mark.parametrize("length,target", [(10, 64), (300, 64), (64, 64), (1, 8)])
def test_resampling_reaches_the_target_length(length, target):
    seq = np.random.randn(length, 25, 3).astype(np.float32)
    assert resample_sequence(seq, target).shape == (target, 25, 3)


def test_upsampling_interpolates_linearly_and_keeps_the_endpoints():
    seq = np.linspace(0.0, 1.0, 3, dtype=np.float32).reshape(3, 1, 1) * np.ones((3, 25, 3), np.float32)
    out = resample_sequence(seq, 5)
    assert out[0] == pytest.approx(seq[0])
    assert out[-1] == pytest.approx(seq[-1])
    assert out[2] == pytest.approx(0.5 * np.ones((25, 3), np.float32))


def test_downsampling_is_uniform_and_keeps_the_endpoints():
    seq = np.arange(100, dtype=np.float32).reshape(100, 1, 1) * np.ones((100, 25, 3), np.float32)
    out = resample_sequence(seq, 10)
    assert out[0, 0, 0] == 0.0
    assert out[-1, 0, 0] == 99.0


def test_centring_moves_the_spine_joint_of_the_first_frame_to_the_origin():
    seq = np.random.randn(2, 12, 25, 3).astype(np.float32) + 5.0
    out = centre_skeleton(seq, joint=1)
    assert np.allclose(out[0, 0, 1], 0.0, atol=1e-5)
    # The same translation is applied to both performers, preserving their
    # relative position.
    assert np.allclose(out[1] - out[0], seq[1] - seq[0], atol=1e-5)


def test_centring_leaves_absent_performers_at_zero():
    seq = np.random.randn(2, 12, 25, 3).astype(np.float32) + 5.0
    seq[1] = 0.0
    out = centre_skeleton(seq, joint=1)
    assert np.array_equal(out[1], np.zeros_like(out[1]))


# ----------------------------------------------------------------- datasets


@pytest.fixture
def toy_archive(tmp_path):
    """A small archive with the fields the real preprocessing script writes."""
    rng = np.random.default_rng(0)
    n = 24
    data = rng.normal(size=(n, 2, 40, 25, 3)).astype(np.float32)
    path = tmp_path / "toy.npz"
    np.savez(
        path,
        data=data,
        length=np.full(n, 40, dtype=np.int32),
        label=(np.arange(n) % 60).astype(np.int64),
        subject=np.array([NTU60_XSUB_TRAIN[i % len(NTU60_XSUB_TRAIN)] if i % 2 else 3
                          for i in range(n)], dtype=np.int16),
        camera=np.array([(i % 3) + 1 for i in range(n)], dtype=np.int16),
        setup=np.array([(i % 4) + 1 for i in range(n)], dtype=np.int16),
    )
    return path


def test_dataset_splits_are_disjoint_and_exhaustive(toy_archive):
    train = NTUSkeletonDataset(toy_archive, "ntu60", "xsub", "train", seq_len=16)
    test = NTUSkeletonDataset(toy_archive, "ntu60", "xsub", "test", seq_len=16)
    assert len(train) + len(test) == 24
    assert set(train.index).isdisjoint(set(test.index))


def test_cross_view_protocol_uses_cameras_two_and_three_for_training(toy_archive):
    train = NTUSkeletonDataset(toy_archive, "ntu60", "xview", "train", seq_len=16)
    with np.load(toy_archive) as z:
        cameras = z["camera"]
    assert set(cameras[train.index].tolist()) <= set(NTU60_XVIEW_TRAIN)


def test_cross_setup_protocol_trains_on_even_setups(toy_archive):
    train = NTUSkeletonDataset(toy_archive, "ntu120", "xset", "train", seq_len=16)
    with np.load(toy_archive) as z:
        setups = z["setup"]
    assert all(s % 2 == 0 for s in setups[train.index].tolist())


def test_dataset_item_shapes_and_centring(toy_archive):
    ds = NTUSkeletonDataset(toy_archive, "ntu60", "xsub", "train", seq_len=16, num_persons=2)
    item = ds[0]
    assert item["skeleton"].shape == (2, 16, 25, 3)
    assert item["label"].dtype == torch.long
    assert torch.allclose(item["skeleton"][0, 0, 1], torch.zeros(3), atol=1e-5)


def test_physical_time_scale_returns_the_sampling_interval(toy_archive):
    ds = NTUSkeletonDataset(toy_archive, "ntu60", "xsub", "train", seq_len=16, time_scale="physical")
    assert float(ds[0]["delta"]) == pytest.approx(40.0 / (30.0 * 15.0))


def test_invalid_protocol_is_rejected(toy_archive):
    with pytest.raises(ValueError):
        NTUSkeletonDataset(toy_archive, "ntu60", "xset", "train")
    with pytest.raises(ValueError):
        NTUSkeletonDataset(toy_archive, "ntu120", "xview", "train")


def test_missing_archive_reports_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="preprocess_ntu"):
        NTUSkeletonDataset(tmp_path / "absent.npz", "ntu60", "xsub", "train")


def test_official_protocol_subject_lists():
    assert len(NTU60_XSUB_TRAIN) == 20
    assert len(NTU120_XSUB_TRAIN) == 53
    assert set(NTU60_XSUB_TRAIN) <= set(NTU120_XSUB_TRAIN)


def test_synthetic_train_and_test_share_the_class_prototypes():
    a = SyntheticSkeletonDataset(num_samples=8, seed=0)
    b = SyntheticSkeletonDataset(num_samples=8, seed=1)
    assert np.array_equal(a.base, b.base)
    assert np.array_equal(a.freq, b.freq)


# ----------------------------------------------------------------- metrics


def test_topk_accuracy():
    logits = torch.tensor([[0.1, 0.9, 0.0],    # top-1 correct
                           [0.8, 0.1, 0.5],    # target 2 is second, so top-2 only
                           [0.2, 0.3, 0.9]])   # target 0 is last, so neither
    targets = torch.tensor([1, 2, 0])
    acc = topk_accuracy(logits, targets, ks=(1, 2))
    assert acc[1] == pytest.approx(100.0 / 3)
    assert acc[2] == pytest.approx(200.0 / 3)


def test_topk_clamps_k_to_the_number_of_classes():
    logits = torch.tensor([[0.1, 0.9], [0.7, 0.3]])
    targets = torch.tensor([1, 0])
    assert topk_accuracy(logits, targets, ks=(5,))[5] == pytest.approx(100.0)


def test_confusion_matrix_and_per_class_accuracy():
    preds = np.array([0, 0, 1, 1, 2])
    targets = np.array([0, 1, 1, 1, 2])
    cm = confusion_matrix(preds, targets, 3)
    assert cm.sum() == 5
    assert cm[1, 1] == 2 and cm[1, 0] == 1
    acc = per_class_accuracy(preds, targets, 3)
    assert acc[0] == pytest.approx(100.0)
    assert acc[1] == pytest.approx(200.0 / 3)
    assert mean_class_accuracy(preds, targets, 3) == pytest.approx(np.nanmean(acc))


def test_per_class_accuracy_is_nan_for_absent_classes():
    acc = per_class_accuracy(np.array([0]), np.array([0]), 3)
    assert np.isnan(acc[1]) and np.isnan(acc[2])


# ----------------------------------------------------------------- training loop


def test_training_reduces_the_loss_and_writes_checkpoints(tmp_path):
    set_seed(0)
    cfg = Config()
    cfg.data.dataset = "synthetic"
    cfg.data.seq_len = 12
    cfg.data.num_workers = 0
    cfg.model.num_classes = 10
    cfg.model.num_persons = 1
    cfg.model.depth = 1
    cfg.model.embed_dim = 64
    cfg.train.epochs = 2
    cfg.train.batch_size = 8
    cfg.train.lr = 1e-3
    cfg.train.device = "cpu"
    cfg.train.log_interval = 0
    cfg.train.out_dir = str(tmp_path / "run")

    train_loader, test_loader = build_dataloaders(cfg.data, cfg.train, num_persons=1)
    # Keep the smoke test quick: a couple of batches is enough to move the loss.
    train_loader.dataset.num_samples = 32
    test_loader.dataset.num_samples = 16

    device = resolve_device(cfg.train.device)
    model = build_model(cfg.model, cfg.data.seq_len).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    before = evaluate(model, test_loader, criterion, device, cfg.model.num_classes)["loss"]

    best, metrics = fit(model, train_loader, test_loader, cfg, device)

    assert metrics["loss"] < before
    assert 0.0 <= best <= 100.0
    assert (tmp_path / "run" / "best.pt").exists()
    assert (tmp_path / "run" / "last.pt").exists()
    assert (tmp_path / "run" / "history.jsonl").exists()
    assert (tmp_path / "run" / "config.json").exists()


def test_tau_is_annealed_across_epochs(tmp_path):
    from mgdgt.engine import train_one_epoch

    set_seed(0)
    cfg = Config()
    cfg.model.num_classes = 10
    cfg.model.depth = 1
    cfg.model.embed_dim = 64
    cfg.train.epochs = 10
    cfg.train.batch_size = 4
    cfg.train.log_interval = 0
    cfg.data.seq_len = 12

    ds = SyntheticSkeletonDataset(num_samples=8, num_classes=10, seq_len=12, num_persons=1)
    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    model = build_model(cfg.model, 12)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    first = train_one_epoch(model, loader, opt, torch.nn.CrossEntropyLoss(),
                            torch.device("cpu"), cfg, 0)
    last = train_one_epoch(model, loader, opt, torch.nn.CrossEntropyLoss(),
                           torch.device("cpu"), cfg, 9)
    assert first["tau"] == pytest.approx(1.0)
    assert last["tau"] == pytest.approx(0.1)
    assert model.tau == pytest.approx(0.1)
