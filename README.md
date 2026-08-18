# MG-DGT — Motion-Guided Dynamic Graph Transformer

Reference PyTorch implementation of

> **Motion-Guided Dynamic Graph Construction with Kinematic-Aware Transformer for Skeleton Action Recognition**
> Kabul Khudaybergenov and Avazjon Marakhimov

A single-stream architecture for skeleton-based action recognition that builds an
**action-specific graph directly from motion** instead of relying on the fixed
skeleton topology, and processes it with a kinematic-aware Transformer. A
differentiable edge predictor infers a **per-frame adjacency matrix** from
short-term motion cues and sparsifies it with Gumbel-softmax, so the model can
discover connections between joints that share no bone — the two hands during a
clap, for instance. The whole model is trained end to end from action labels
alone; there is no auxiliary loss on the graph and no multi-stream ensembling.

---

## Architecture

```
skeleton sequence  (B, M, T, N, 3)
        │
        ├─ velocity  v = (p_t − p_{t−1}) / δ                      Eq. (3)
        │
        ├─ pairwise motion features  m_ij = [v_i ; v_j ; ‖p_i−p_j‖ ; cos θ_ij]   Eq. (5–6)
        │        │
        │        └─ edge predictor MLP → s_ij → Gumbel-softmax → A^(t)    Eq. (8–9)
        │                                        sparse per-frame adjacency
        │
        ├─ kinematic node features  x_i = [p_i ; v_i ; limb angles]  ∈ ℝ³⁺³⁺²ᵁ   Eq. (7)
        │
        ├─ graph attention encoder, gated by A^(t)                 Eq. (10–11)
        │        → joint embeddings  h_i ∈ ℝ^{d_out}
        │
        ├─ flatten to a frame descriptor, project to D, add positions, prepend [CLS]
        │
        ├─ temporal Transformer, L layers                          Eq. (12–13)
        │
        └─ MLP classifier on the [CLS] token                       Eq. (14)
```

| Component | Setting | Where |
|---|---|---|
| Sequence length `T` | 64 frames | `data.seq_len` |
| Joints `N`, limb angles `U` | 25, 14 → node dim 34 | `mgdgt/skeleton.py` |
| Graph attention | 1 layer, `H = 8` heads, `d_out = 128` | `model.gat_*` |
| Temporal Transformer | `L = 8` layers, `D = 256`, 8 heads, FFN ×4 | `model.depth`, `model.embed_dim` |
| Gumbel temperature `τ` | annealed 1.0 → 0.1 over training | `model.tau_start/tau_end` |
| Inference threshold | 0.5 on `p_ij` | `model.edge_threshold` |
| Optimiser | Adam, lr `1e-4`, batch 32, 100 epochs | `train.*` |
| Parameters | **7.28 M** | `python main.py profile` |

---

## Installation

```bash
git clone https://github.com/<user>/MG-DGT.git
cd MG-DGT
pip install -r requirements.txt      # PyTorch ≥ 2.0 and NumPy are the only hard dependencies
pip install -e .                     # optional, installs the `mg-dgt` command
```

Optional extras: `pyyaml` for the full YAML syntax (a small fallback parser
covers the shipped configs without it), `fvcore` for FLOP counting, `pytest`
for the test suite.

Check the installation without any dataset — this trains on synthetic sequences
and should reach 100 % within a few epochs:

```bash
python main.py demo --epochs 8
```

---

## Dataset preparation

Request the raw skeleton archives from the
[ROSE Lab](https://rose1.ntu.edu.sg/dataset/actionRecognition/) and unpack them.
Then convert them once:

```bash
# NTU RGB+D 60  →  a single .npz
python scripts/preprocess_ntu.py \
    --raw-dir /data/nturgb+d_skeletons \
    --out data/ntu60.npz \
    --ignore-file data/NTU_RGBD_samples_with_missing_skeletons.txt

# NTU RGB+D 120  →  a directory archive that is memory-mapped at training time
python scripts/preprocess_ntu.py \
    --raw-dir /data/nturgb+d_skeletons /data/nturgb+d_skeletons120 \
    --out data/ntu120 --dtype float16 \
    --ignore-file data/NTU_RGBD120_samples_with_missing_skeletons.txt
```

The script parses each `.skeleton` file, keeps the two most active bodies, and
stores the raw coordinates with their true lengths. Centring and resampling are
deliberately *not* baked in: they happen on the fly, so `T` and the centre joint
can be changed without rebuilding the archive.

Sizes to expect: NTU 60 is about 10 GB in `float32`, NTU 120 about 10 GB in
`float16`. Pass `--limit` to convert a handful of files first if you want to
check the path before committing to the full run.

---

## Training

```bash
# NTU RGB+D 60, Cross-Subject
python main.py train --config configs/ntu60_xsub.yaml

# NTU RGB+D 120, Cross-Setup, mixed precision
python main.py train --config configs/ntu120_xset.yaml --amp
```

Four configs ship with the repository — `ntu60_xsub`, `ntu60_xview`,
`ntu120_xsub`, `ntu120_xset` — all at the operating point of the paper. Any
field can be overridden from the command line:

```bash
python main.py train --config configs/ntu60_xsub.yaml --depth 10 --gat-heads 16 --seq-len 80
```

Each run writes `best.pt`, `last.pt`, `config.json`, `history.jsonl`, and
`train.log` to `train.out_dir`.

### Evaluation

```bash
python main.py eval --config configs/ntu60_xsub.yaml \
    --checkpoint runs/ntu60_xsub/best.pt \
    --save-confusion results/cm_xsub.npy \
    --save-per-class results/per_class_xsub.csv
```

### Complexity and runtime

```bash
python main.py profile --config configs/ntu60_xsub.yaml --fp16 --json results/profile.json
```

Reports parameters, FLOPs (with `fvcore`), peak memory, single-sequence
latency, batched throughput, and the per-stage breakdown — measured as medians
over 200 runs after 50 warm-up runs with explicit device synchronisation, the
protocol used in the paper.

### Inspecting the learned graph

```bash
python main.py graph --config configs/ntu60_xsub.yaml \
    --checkpoint runs/ntu60_xsub/best.pt --save-adjacency results/adj.npy
```

Prints the mean number of active edges per frame and the frame-to-frame
adjacency IoU, the two diagnostics used to explain the effect of temporal
resampling on the learned topology.

---

## Reproducing the studies

`scripts/run_ablations.py` runs each study of Section 4 as a sequence of full
training runs under an identical schedule:

```bash
python scripts/run_ablations.py --study loo     --config configs/ntu60_xsub.yaml --out results/loo.csv
python scripts/run_ablations.py --study closest --seeds 3 --out results/closest.csv
python scripts/run_ablations.py --study arch    --dry-run          # list the configurations only
```

| `--study` | What it varies | Paper table |
|---|---|---|
| `components` | progressive addition of each component | Component ablation |
| `loo` | leave-one-out removal from the full model | Leave-one-out |
| `closest` | the five graph-construction mechanisms | Controlled comparison |
| `gat-depth` | 1–4 graph attention layers | Depth of the spatial encoder |
| `resampling` | sequence length `T` and the velocity time scale | Resampling study |
| `graph-params` | final `τ` and the sparsification threshold | Dynamic-graph sensitivity |
| `arch` | `H`, `L`, `T` | Architectural sensitivity |

Each study is as expensive as its number of configurations times one training
run, so budget accordingly.

### Individual ablation switches

Any single configuration can also be run directly:

```bash
python main.py train --config configs/ntu60_xsub.yaml --no-velocity        # zero the velocity entries
python main.py train --config configs/ntu60_xsub.yaml --no-limb-angles     # zero the limb-angle entries
python main.py train --config configs/ntu60_xsub.yaml --no-gat             # flatten and project instead
python main.py train --config configs/ntu60_xsub.yaml --no-gumbel          # dense learned adjacency
python main.py train --config configs/ntu60_xsub.yaml --no-transformer     # average-pool over frames
python main.py train --config configs/ntu60_xsub.yaml --graph physical     # fixed skeleton topology
```

A disabled feature is **zeroed rather than removed**, so the node descriptor
keeps its dimension in every configuration — the leave-one-out protocol of the
paper, which makes the variants comparable.

---

## Repository layout

```
mgdgt/
  skeleton.py      NTU joint layout, bones, the 14 limb angles
  kinematics.py    velocity, Δt, limb-angle encoding, pairwise motion features
  graph.py         edge predictor, Gumbel sparsification, and the four comparison mechanisms
  gat.py           adjacency-gated graph attention layer and encoder
  transformer.py   temporal Transformer encoder and the MLP head
  model.py         the full model, ablation switches, two-person fusion, graph statistics
  datasets/        NTU loaders, official protocols, synthetic set
  engine.py        training and evaluation loops, τ annealing
  profiling.py     parameters, FLOPs, latency, memory, stage breakdown
  metrics.py       top-k, per-class accuracy, confusion matrix
  config.py        dataclass configs with YAML/JSON loading
  cli.py           the command-line interface
main.py            launcher: train | eval | profile | graph | demo
configs/           the four benchmark configurations
scripts/           dataset preprocessing and the ablation runner
tests/             91 unit tests
```

---

## Implementation notes

A few points where the code makes a choice the paper leaves open, or where a
reader might expect something different:

- **Two-person actions.** Each performer is encoded separately by the shared
  graph and graph-attention encoder; the two frame-descriptor sequences are
  combined by element-wise max-pooling before the temporal Transformer, which
  makes the result independent of the order of the skeletons. Set
  `model.person_fusion` to `mean` or `primary` to change this.
- **Temperature.** `τ` appears twice, in `p_ij = σ(s_ij/τ)` and again inside the
  Gumbel-softmax, exactly as written in the paper. Sampling therefore sharpens
  quickly as `τ` is annealed; the gradient reaching the edge predictor grows
  accordingly, and the anneal from 1.0 to 0.1 keeps early training smooth.
- **GAT depth beyond one layer.** Section 3.4 says intermediate layers
  concatenate their heads, while the depth-study cost figures imply they are
  averaged (`a second layer takes 128-dimensional inputs`). The default follows
  the text (`gat_concat_hidden: true`); set it to `false` to reproduce the
  parameter and FLOP figures of that table. With the single layer used
  throughout, the two rules coincide.
- **No auxiliary loss.** Nothing supervises the graph, so a degenerate solution
  in which the edge predictor emits only self-loops is reachable in principle;
  it is what the synthetic demo converges to, since self-loops already solve
  that task. On real data the classification loss is what keeps the edges alive.
  `python main.py graph` reports the edge density, which is the quantity to
  watch if training does not behave.
- **FLOPs** require `fvcore`; without it the profile report says so rather than
  reporting an estimate.

---

## Tests

```bash
pip install pytest
python -m pytest tests -q
```

The suite covers the kinematic equations against hand-computed values, the
symmetry and sparsity properties of every graph mechanism, gradient flow through
the Gumbel relaxation, attention masking on empty neighbourhoods, the official
dataset protocols, resampling and centring, the metrics, and a short end-to-end
training run.

---

## Citation

```bibtex
@article{khudaybergenov2026mgdgt,
  title   = {Motion-Guided Dynamic Graph Construction with Kinematic-Aware
             Transformer for Skeleton Action Recognition},
  author  = {Khudaybergenov, Kabul and Marakhimov, Avazjon},
  journal = {Applied Sciences},
  year    = {2026}
}
```

If you use the NTU RGB+D benchmarks, please also cite Shahroudy et al. (2016)
and Liu et al. (2020).

## License

MIT — see [LICENSE](LICENSE). The NTU RGB+D datasets are distributed under their
own terms by the ROSE Lab and are not included here.
