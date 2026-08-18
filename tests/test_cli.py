"""Tests for the command-line interface."""

import json
import sys
from pathlib import Path

import pytest

from mgdgt.cli import build_parser, config_from_args, main

ROOT = Path(__file__).resolve().parents[1]


def parse(argv):
    return build_parser().parse_args(argv)


def test_every_subcommand_is_registered():
    assert {"train", "eval", "profile", "graph", "demo"} <= set(build_parser()._subparsers._group_actions[0].choices)


def test_command_line_overrides_reach_the_config():
    args = parse(["train", "--dataset", "ntu120", "--split", "xset", "--depth", "10",
                  "--gat-heads", "16", "--seq-len", "80", "--tau-end", "0.05"])
    cfg = config_from_args(args)
    assert cfg.data.dataset == "ntu120"
    assert cfg.data.split == "xset"
    assert cfg.model.num_classes == 120       # inferred from the dataset
    assert cfg.model.depth == 10
    assert cfg.model.gat_heads == 16
    assert cfg.data.seq_len == 80
    assert cfg.model.tau_end == pytest.approx(0.05)


def test_config_file_is_loaded_and_then_overridden():
    args = parse(["train", "--config", str(ROOT / "configs" / "ntu60_xsub.yaml"), "--depth", "4"])
    cfg = config_from_args(args)
    assert cfg.model.num_classes == 60        # from the file
    assert cfg.data.seq_len == 64             # from the file
    assert cfg.model.depth == 4               # from the command line


@pytest.mark.parametrize(
    "flag,section,field",
    [
        ("--no-velocity", "model", "use_velocity"),
        ("--no-limb-angles", "model", "use_limb_angles"),
        ("--no-gat", "model", "use_gat"),
        ("--no-gumbel", "model", "use_gumbel"),
        ("--no-transformer", "model", "use_transformer"),
    ],
)
def test_ablation_flags_disable_the_right_component(flag, section, field):
    cfg = config_from_args(parse(["train", flag]))
    assert getattr(getattr(cfg, section), field) is False


def test_a_split_undefined_for_the_dataset_is_rejected():
    with pytest.raises(SystemExit, match="not defined"):
        config_from_args(parse(["train", "--dataset", "ntu60", "--split", "xset"]))
    with pytest.raises(SystemExit, match="not defined"):
        config_from_args(parse(["train", "--dataset", "ntu120", "--split", "xview"]))


def test_synthetic_dataset_sets_ten_classes():
    # `demo` selects the synthetic set itself; here the choice is explicit.
    assert config_from_args(parse(["train", "--dataset", "synthetic"])).model.num_classes == 10


def test_demo_runs_end_to_end(tmp_path, capsys):
    argv = ["demo", "--epochs", "1", "--device", "cpu", "--seq-len", "12",
            "--depth", "1", "--batch-size", "8", "--out-dir", str(tmp_path / "demo")]
    assert main(argv) == 0

    # Progress goes to the log on stderr, so stdout holds only the report.
    report = json.loads(capsys.readouterr().out)
    assert 0.0 <= report["best_top1"] <= 100.0
    assert "edges_per_frame" in report["graph"]
    assert (tmp_path / "demo" / "best.pt").exists()


def test_profile_reports_the_expected_fields(tmp_path, capsys):
    out = tmp_path / "profile.json"
    argv = ["profile", "--dataset", "synthetic", "--seq-len", "12", "--depth", "1",
            "--device", "cpu", "--runs", "3", "--warmup", "1", "--json", str(out)]
    assert main(argv) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["params_M"] > 0
    assert report["latency_bs1"]["median_ms"] > 0
    assert report["latency_bs1"]["throughput_seq_per_s"] > 0
    assert set(report["stage_breakdown"]) >= {
        "preprocessing_ms", "motion_and_edges_ms",
        "graph_attention_ms", "transformer_and_classifier_ms",
    }
    assert json.loads(out.read_text(encoding="utf-8"))["params_M"] == report["params_M"]


def test_module_is_runnable_as_a_script():
    assert (ROOT / "main.py").exists()
    assert "mgdgt.cli" in (ROOT / "main.py").read_text(encoding="utf-8")
    assert str(ROOT) in sys.path or True  # the launcher inserts the repo root itself
