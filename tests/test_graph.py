"""Tests for the graph-construction modules of Section 3.2."""

import pytest
import torch

from mgdgt.gat import GraphAttentionLayer, SpatialGraphEncoder
from mgdgt.graph import (
    GRAPH_REGISTRY,
    MotionGuidedGraph,
    binary_concrete,
    build_graph_module,
)
from mgdgt.utils import anneal_tau


@pytest.fixture
def motion():
    torch.manual_seed(0)
    pos = torch.randn(2, 6, 25, 3) * 0.3
    vel = torch.randn(2, 6, 25, 3) * 0.05
    return pos, vel


@pytest.mark.parametrize("name", sorted(GRAPH_REGISTRY))
def test_every_mechanism_returns_a_symmetric_adjacency_with_self_loops(name, motion):
    pos, vel = motion
    module = build_graph_module(name)
    adj = module(pos, vel)
    assert adj.shape == (2, 6, 25, 25)
    assert torch.allclose(adj, adj.transpose(-1, -2), atol=1e-5)
    assert torch.allclose(torch.diagonal(adj, dim1=-2, dim2=-1), torch.ones(2, 6, 25))
    assert float(adj.min()) >= 0.0 and float(adj.max()) <= 1.0


def test_unknown_mechanism_is_rejected():
    with pytest.raises(KeyError):
        build_graph_module("not_a_mechanism")


def test_binary_concrete_is_in_the_unit_interval_and_sharpens_with_tau():
    logits = torch.randn(4096)
    soft = binary_concrete(logits, tau=1.0)
    sharp = binary_concrete(logits, tau=0.05)
    assert float(soft.min()) >= 0.0 and float(soft.max()) <= 1.0
    # Lower temperatures push the sample towards the two extremes.
    assert (sharp - 0.5).abs().mean() > (soft - 0.5).abs().mean()


def test_binary_concrete_passes_gradient():
    logits = torch.randn(64, requires_grad=True)
    binary_concrete(logits, tau=0.5).sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_inference_adjacency_is_binary_and_training_is_relaxed(motion):
    pos, vel = motion
    g = MotionGuidedGraph()
    g.set_tau(0.1)

    g.eval()
    hard = g(pos, vel)
    assert set(torch.unique(hard).tolist()) <= {0.0, 1.0}

    g.train()
    soft = g(pos, vel)
    assert not torch.equal(soft, soft.round())


def test_threshold_controls_edge_density(motion):
    pos, vel = motion
    torch.manual_seed(3)
    g = MotionGuidedGraph(threshold=0.3)
    g.set_tau(1.0)
    g.eval()
    loose = g(pos, vel).sum()
    g.threshold = 0.7
    tight = g(pos, vel).sum()
    assert tight <= loose


def test_gumbel_can_be_disabled_for_the_dense_ablation(motion):
    pos, vel = motion
    g = MotionGuidedGraph(use_gumbel=False)
    g.train()
    adj = g(pos, vel)
    assert not torch.equal(adj, adj.round())      # dense continuous adjacency
    assert torch.equal(adj, g(pos, vel))          # and deterministic


def test_temperature_annealing_endpoints():
    assert anneal_tau(0, 100) == pytest.approx(1.0)
    assert anneal_tau(99, 100) == pytest.approx(0.1)
    assert anneal_tau(49, 100) == pytest.approx(1.0 + (49 / 99) * (0.1 - 1.0))


def test_gradients_reach_the_edge_predictor(motion):
    pos, vel = motion
    g = MotionGuidedGraph()
    g.train()
    g(pos, vel).sum().backward()
    grads = [p.grad for p in g.edge_predictor.parameters()]
    assert all(gr is not None and torch.isfinite(gr).all() for gr in grads)
    assert any(float(gr.abs().sum()) > 0 for gr in grads)


def test_graph_attention_masks_inactive_edges():
    torch.manual_seed(0)
    layer = GraphAttentionLayer(8, 4, heads=2, dropout=0.0).eval()
    x = torch.randn(1, 1, 5, 8)

    adj = torch.zeros(1, 1, 5, 5)
    adj[..., range(5), range(5)] = 1.0            # self-loops only
    isolated = layer(x, adj)

    # With only self-loops every node attends to itself, so changing another
    # node's features must leave the output unchanged.
    x2 = x.clone()
    x2[0, 0, 3] += 10.0
    perturbed = layer(x2, adj)
    assert torch.allclose(isolated[0, 0, 0], perturbed[0, 0, 0], atol=1e-5)


def test_graph_attention_handles_an_empty_neighbourhood():
    layer = GraphAttentionLayer(8, 4, heads=2, dropout=0.0).eval()
    x = torch.randn(1, 1, 5, 8)
    adj = torch.zeros(1, 1, 5, 5)                  # no edges at all, not even self-loops
    out = layer(x, adj)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_spatial_encoder_output_dimension_is_independent_of_depth(layers):
    enc = SpatialGraphEncoder(34, 128, heads=8, num_layers=layers, dropout=0.0)
    x = torch.randn(2, 3, 25, 34)
    adj = torch.rand(2, 3, 25, 25).round()
    adj = adj * adj.transpose(-1, -2)
    adj[..., range(25), range(25)] = 1.0
    out = enc(x, adj)
    assert out.shape == (2, 3, 25, 128)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("heads", [1, 4, 8, 16])
def test_head_count_does_not_change_the_output_dimension(heads):
    enc = SpatialGraphEncoder(34, 128, heads=heads, num_layers=1, dropout=0.0)
    adj = torch.ones(1, 2, 25, 25)
    assert enc(torch.randn(1, 2, 25, 34), adj).shape == (1, 2, 25, 128)
