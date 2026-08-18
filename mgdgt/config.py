"""Configuration objects for MG-DGT.

The defaults reproduce the operating point of Section 4.3 of the paper:
``T = 64``, ``U = 14`` limb angles, one graph attention layer with ``H = 8``
heads and ``d_out = 128``, a Transformer with ``L = 8`` layers and ``D = 256``,
Adam at ``1e-4``, batch size 32, 100 epochs, and a Gumbel temperature annealed
linearly from 1.0 to 0.1.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict


def _coerce(token: str) -> Any:
    """Convert a YAML scalar to a Python value."""
    t = token.strip().strip('"').strip("'")
    low = t.lower()
    if low in {"true", "false"}:
        return low == "true"
    # As in YAML proper, "none" is an ordinary string; only these are null.
    if low in {"null", "~", ""}:
        return None
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def _parse_simple_yaml(text: str) -> Dict[str, Dict[str, Any]]:
    """Parse the restricted YAML subset used by the shipped configs.

    Only two-level mappings of scalars are supported: a top-level section name
    followed by indented ``key: value`` lines.  Anything richer requires PyYAML.
    """
    data: Dict[str, Dict[str, Any]] = {}
    section: str | None = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith((" ", "\t")):
            name, sep, rest = line.partition(":")
            if not sep or rest.strip():
                raise ValueError(
                    f"line {lineno}: only two-level mappings are supported without PyYAML "
                    f"(pip install pyyaml for the full syntax)"
                )
            section = name.strip()
            data[section] = {}
        else:
            if section is None:
                raise ValueError(f"line {lineno}: indented entry outside any section")
            key, sep, value = line.strip().partition(":")
            if not sep:
                raise ValueError(f"line {lineno}: expected 'key: value'")
            data[section][key.strip()] = _coerce(value)
    return data


@dataclass
class ModelConfig:
    """Architecture hyperparameters."""

    num_classes: int = 60
    num_joints: int = 25
    num_persons: int = 2

    # Graph construction (Section 3.2)
    graph: str = "motion_guided"          # see mgdgt.graph.GRAPH_REGISTRY
    edge_hidden: int = 64
    tau_start: float = 1.0
    tau_end: float = 0.1
    edge_threshold: float = 0.5
    use_gumbel: bool = True
    hard_gumbel: bool = False

    # Kinematic node features (Section 3.3)
    use_velocity: bool = True
    use_limb_angles: bool = True

    # Spatial encoder (Section 3.4)
    use_gat: bool = True
    gat_layers: int = 1
    gat_heads: int = 8                    # H
    gat_out_dim: int = 128                # d_out
    gat_concat_hidden: bool = True

    # Temporal encoder (Section 3.5)
    use_transformer: bool = True          # False -> average pooling fallback
    embed_dim: int = 256                  # D
    depth: int = 8                        # L
    num_heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.1

    # Two-person handling (Section 4.7)
    person_fusion: str = "max"            # max | mean | primary


@dataclass
class DataConfig:
    """Dataset and preprocessing options."""

    dataset: str = "ntu60"                # ntu60 | ntu120 | synthetic
    split: str = "xsub"                   # xsub | xview (ntu60) | xset (ntu120)
    data_path: str = "data/ntu60.npz"
    seq_len: int = 64                     # T
    fps: float = 30.0                     # f_s of the Kinect v2 sensor
    time_scale: str = "normalised"        # normalised (delta=1) | physical (delta=dt)
    centre_joint: int = 1                 # middle of the spine
    num_workers: int = 4


@dataclass
class TrainConfig:
    """Optimisation schedule."""

    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.0
    optimizer: str = "adam"
    scheduler: str = "none"               # none | cosine | step
    label_smoothing: float = 0.0
    grad_clip: float = 0.0
    amp: bool = False
    seed: int = 1
    device: str = "cuda"
    out_dir: str = "runs/mgdgt"
    log_interval: int = 50
    eval_interval: int = 1
    resume: str = ""


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        def build(sub_cls, values):
            known = {f.name for f in fields(sub_cls)}
            unknown = set(values) - known
            if unknown:
                raise KeyError(f"unknown {sub_cls.__name__} keys: {sorted(unknown)}")
            return sub_cls(**values)

        return cls(
            model=build(ModelConfig, d.get("model", {})),
            data=build(DataConfig, d.get("data", {})),
            train=build(TrainConfig, d.get("train", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Load a config from a ``.json`` or ``.yaml`` file.

        PyYAML is used when it is installed; otherwise the small parser below
        handles the two-level mappings of the shipped configs, so that the
        package has no hard dependency beyond PyTorch and NumPy.
        """
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml

                data = yaml.safe_load(text) or {}
            except ImportError:
                data = _parse_simple_yaml(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data)

    def override(self, dotted: Dict[str, Any]) -> "Config":
        """Apply ``{"model.depth": 10}``-style overrides in place."""
        for key, value in dotted.items():
            if value is None:
                continue
            section, _, name = key.partition(".")
            if not name or not hasattr(self, section):
                raise KeyError(f"invalid override {key!r}; expected section.field")
            target = getattr(self, section)
            if not hasattr(target, name):
                raise KeyError(f"{section} has no field {name!r}")
            setattr(target, name, value)
        return self
