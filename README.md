# TinyVLM

[![CI](https://github.com/Zanteni/tiny-vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/Zanteni/tiny-vlm/actions/workflows/ci.yml)

A ~2.4M-parameter vision-language model that looks at a 64×64 synthetic
scene and spells its one-word description letter by letter
(`largeredcircle`, `smallbluesquareleftoflargeyellowtriangle`).

```
image → CNN encoder → 64 visual tokens ─┐
                                        ├→ prefix-LM Transformer decoder → l a r g e … <eos>
                 letters so far ────────┘   (handwritten attention, 2-D axial RoPE)
```

Design, UML diagrams and the rationale for every abstraction are in
**[docs/architecture.md](docs/architecture.md)**.

## Installation

```bash
git clone https://github.com/Zanteni/tiny-vlm.git && cd tiny-vlm
pip install -e ".[wandb]"        # runtime + W&B logging
pip install -e ".[all]"          # + dev tools (pytest, ruff, pre-commit)
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.2.

## Quick start

```bash
tinyvlm-data --out-dir data                                   # official dataset (fixed seed + splits)
tinyvlm-train configs/baseline.yaml                           # train
tinyvlm-eval  --checkpoint checkpoints/baseline/best.pt       # test + test_heldout metrics
tinyvlm-generate --checkpoint checkpoints/baseline/best.pt --image scene.png
tinyvlm-bench --config configs/baseline.yaml --checkpoint checkpoints/baseline/best.pt
```

Any config value can be overridden on the command line:

```bash
tinyvlm-train configs/blind.yaml train.seed=1 train.lr=1e-3 train.loggers=[console]
```

### Python API

```python
import torch
from tinyvlm import GENERATORS, VLMConfig, build_model
from tinyvlm.data import decode

model = build_model(VLMConfig(visual_tokenizer="cnn"))
ids = GENERATORS.build("cached", max_len=45).generate(model, torch.rand(2, 3, 64, 64))
print([decode(row) for row in ids.tolist()])
```

## Repository layout

```
src/tinyvlm/
├── model/          VisualTokenizer (cnn|blind) · PositionalEncoding (axial_rope|none)
│                   AttentionMask (prefix_lm|causal) · KVCache · attention · decoder · TinyVLM
├── inference/      Generator (naive|cached)
├── data/           tokenizer · Batch/TokenizedSplit · PaddingPolicy · BatchSource · shapescenes (RLS generator)
├── training/       Trainer · Objective · LRSchedule · Callbacks · Loggers (console|wandb) · Checkpointer · factory
├── evaluation/     parser · Metrics (exact_match|cer|per_attribute|length_accuracy) · evaluator
├── benchmark/      Timers/MemoryMeters (per device) · Workloads · runner
├── cli/            console entry points
├── config.py       TrainConfig, YAML loading (`extends:`), overrides
├── registry.py     name → implementation lookup
└── reproducibility.py  seeding, determinism policy, run provenance
configs/            baseline.yaml · blind.yaml · kaggle/*.yaml
tests/              unit/ · integration/
scripts/            Kaggle setup + experiment sweep
docs/               architecture.md (UML)
```

## Training on Kaggle (results → W&B)

1. Notebook settings: **GPU T4 x2** (or P100), **Internet on**.
2. Add-ons → Secrets → add `WANDB_API_KEY`, attach it to the notebook.
3. Cells:

```bash
!git clone https://github.com/Zanteni/tiny-vlm.git
%cd tiny-vlm
!python scripts/kaggle_setup.py                              # install + wandb login + dataset
!bash scripts/kaggle_smoke.sh                                # ~2 min GPU pre-flight
!EXPERIMENTS="baseline blind" SEEDS="0" bash scripts/run_kaggle.sh
```

The sweep trains each experiment × seed (multi-GPU through `accelerate launch`
when more than one GPU is visible), evaluates on `test` and `test_heldout`,
and finally benchmarks CPU vs GPU. Training curves, sample tables, eval
summaries, error tables, the benchmark table and each run's provenance go to
the W&B project `tiny-vlm`. Kaggle GPUs have no native bf16, so
`configs/kaggle/*` use `fp16`.

## Experiments

Each config changes exactly one thing relative to `kaggle/baseline`:

| Config | Change | Question |
|---|---|---|
| `kaggle/baseline` | — | reference |
| `kaggle/blind` | `visual_tokenizer: blind` | how much comes from the language prior alone? |
| `kaggle/causal_mask` | `attention_mask: causal` | does bidirectional visual attention matter? |
| `kaggle/no_rope` | `positional_encoding: none` | can relations be learned without positions? |

## Reproducibility

- **Seeds** — one `train.seed` seeds Python, NumPy and PyTorch (all devices);
  data order derives from it and is identical across ranks.
- **Determinism** — `train.determinism: strict` enables deterministic
  algorithms (bitwise-repeatable on the same hardware/software; verified by
  `tests/integration/test_pipeline.py::test_same_seed_is_bitwise_reproducible`).
  `fast` (default) enables cuDNN autotuning.
- **Provenance** — every checkpoint directory contains the resolved config
  (`<name>.yaml`) and `run_info.json`: git commit + dirty flag, package/
  PyTorch/CUDA/cuDNN versions, GPU names, SHA-256 fingerprints of the data,
  and the exact command. The same record is logged to W&B.
- **Data** — `tinyvlm-data` regenerates the dataset bit-for-bit (fixed seed
  and splits from the brief); compare `data_meta_sha` / `data_train_sha`.

To reproduce a run: check out `git_commit`, then
`tinyvlm-train <checkpoint_dir>/final.yaml`.

## Development

```bash
pip install -e ".[all]" && pre-commit install
make lint        # ruff check + format check
make test        # unit + integration
pytest tests/unit -q
```

CI runs lint and the full test suite on Python 3.10 and 3.12 for every push and pull request.
See [CHANGELOG.md](CHANGELOG.md) for release notes and [AI_USAGE.md](AI_USAGE.md) for the AI-assistance log.
