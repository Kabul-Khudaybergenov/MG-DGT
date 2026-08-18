"""Tests for the full MG-DGT model, its ablation switches, and its config."""

import json

import pytest
import torch

from mgdgt.config import Config, ModelConfig
from mgdgt.model import build_model, count_parameters


@pytest.fixture
def batch():
    torch.manual_seed(0)
    return torch.randn(2, 2, 16, 25, 3) * 0.3


def test_forward_shapes_and_parameter_count(batch):
    model = build_model(ModelConfig(num_classes=60), seq_len=16)
    out = model(batch, return_adjacency=True)
    assert out.logits.shape == (2, 60)
    assert out.adjacency.shape == (2, 2, 16, 25, 25)
    # The paper reports 7.2 M parameters for the operating point.
    assert 7.0e6 < count_parameters(model) < 7.5e6


def test_single_person_input_is_accepted(batch):
    model = build_model(ModelConfig(num_classes=60), seq_len=16)
    assert model(batch[:, 0]).logits.shape == (2, 60)


def test_two_person_fusion_is_order_independent(batch):
    model = build_model(ModelConfig(num_classes=60, person_fusion="max"), seq_len=16).eval()
    model.set_tau(0.1)
    with torch.no_grad():
        a = model(batch).logits
        b = model(batch.flip(1)).logits
    assert torch.allclose(a, b, atol=1e-4)


def test_primary_fusion_ignores_the_second_skeleton(batch):
    model = build_model(ModelConfig(num_classes=60, person_fusion="primary"), seq_len=16).eval()
    model.set_tau(0.1)
    other = batch.clone()
    other[:, 1] = torch.randn_like(other[:, 1])
    with torch.no_grad():
        assert torch.allclose(model(batch).logits, model(other).logits, atol=1e-5)


@pytest.mark.parametrize(
    "switch",
    ["use_velocity", "use_limb_angles", "use_gat", "use_gumbel", "use_transformer"],
)
def test_every_leave_one_out_configuration_runs(switch, batch):
    cfg = ModelConfig(num_classes=60)
    setattr(cfg, switch, False)
    model = build_model(cfg, seq_len=16)
    logits = model(batch).logits
    assert logits.shape == (2, 60)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "graph",
    ["motion_guided", "physical", "global_learned", "channel_refined", "sequence_actional"],
)
def test_controlled_comparison_variants_run(graph, batch):
    model = build_model(ModelConfig(num_classes=60, graph=graph), seq_len=16)
    assert model(batch).logits.shape == (2, 60)


def test_gradients_reach_every_parameter(batch):
    model = build_model(ModelConfig(num_classes=60), seq_len=16)
    model.train()
    loss = torch.nn.functional.cross_entropy(model(batch).logits, torch.tensor([3, 17]))
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert missing == []
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_physical_time_scale_changes_the_prediction(batch):
    model = build_model(ModelConfig(num_classes=60), seq_len=16).eval()
    model.set_tau(0.1)
    with torch.no_grad():
        normalised = model(batch, delta=1.0).logits
        physical = model(batch, delta=torch.tensor([0.05, 0.03])).logits
    assert not torch.allclose(normalised, physical)


def test_graph_statistics_report_density_and_stability(batch):
    model = build_model(ModelConfig(num_classes=60), seq_len=16)
    stats = model.graph_statistics(batch)
    assert 0.0 <= stats["edges_per_frame"] <= 25 * 24 / 2
    assert 0.0 <= stats["iou_t_t1"] <= 1.0


def test_graph_statistics_restore_the_training_mode(batch):
    model = build_model(ModelConfig(num_classes=60), seq_len=16)
    model.train()
    model.graph_statistics(batch)
    assert model.training


def test_sequence_longer_than_the_positional_table_is_rejected():
    model = build_model(ModelConfig(num_classes=60), seq_len=16)
    with pytest.raises(ValueError, match="positional table"):
        model(torch.randn(1, 1, 200, 25, 3))


def test_config_round_trip(tmp_path):
    cfg = Config()
    cfg.model.depth = 10
    cfg.data.split = "xview"
    path = tmp_path / "cfg.json"
    cfg.save(path)
    restored = Config.load(path)
    assert restored.model.depth == 10
    assert restored.data.split == "xview"
    assert json.loads(path.read_text())["train"]["lr"] == cfg.train.lr


def test_config_rejects_unknown_fields():
    with pytest.raises(KeyError):
        Config.from_dict({"model": {"not_a_field": 1}})
    with pytest.raises(KeyError):
        Config().override({"model.not_a_field": 1})


def test_shipped_configs_load_and_match_the_paper():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs"
    expected = {"ntu60_xsub": 60, "ntu60_xview": 60, "ntu120_xsub": 120, "ntu120_xset": 120}
    for name, classes in expected.items():
        cfg = Config.load(root / f"{name}.yaml")
        assert cfg.model.num_classes == classes
        assert cfg.data.seq_len == 64          # T
        assert cfg.model.gat_heads == 8        # H
        assert cfg.model.depth == 8            # L
        assert cfg.model.embed_dim == 256      # D
        assert cfg.model.tau_start == 1.0 and cfg.model.tau_end == 0.1
        assert cfg.train.lr == pytest.approx(1e-4)
        assert cfg.train.batch_size == 32 and cfg.train.epochs == 100
