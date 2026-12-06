# TinyVLM

A ~2.4M-parameter vision-language model that looks at a 64×64 synthetic
scene and spells its one-word description letter by letter
(`largeredcircle`, `smallbluesquareleftoflargeyellowtriangle`).

```
image → CNN encoder → 64 visual tokens ─┐
                                        ├→ prefix-LM Transformer decoder (handwritten attention, axial RoPE) → letters → <eos>
                 letters so far ────────┘
```

Architecture, UML diagrams, and the rationale for every abstraction are in
**[docs/architecture.md](docs/architecture.md)**.

## Layout

```
src/
  model/        VisualTokenizer (cnn | blind), PositionalEncoding (axial_rope | none),
                AttentionMask (prefix_lm | causal), KVCache, attention, decoder, TinyVLM
  inference/    Generator (naive | cached)
  training/     Trainer, Objective, LRSchedule, Callbacks, Loggers (console | wandb), Checkpointer
  data.py       TokenizedSplit, PaddingPolicy, BatchSource (device_resident | dataloader)
  train.py      composition root / CLI
  evaluate.py   Metrics (exact_match, cer, per_attribute, length_accuracy) / CLI
  benchmark.py  CPU vs GPU: train step, naive vs cached generation, data pipelines / CLI
configs/        baseline.yaml, blind.yaml, kaggle/*.yaml   (`extends:` inheritance)
scripts/        kaggle_setup.py, run_kaggle.sh
```

## Training on Kaggle (results → W&B)

1. Notebook settings: **GPU T4 x2** (or P100), **Internet on**.
2. Add-ons → Secrets → add `WANDB_API_KEY`, attach it to the notebook.
3. Cells:

```bash
!git clone <this repo> tiny-vlm && cd tiny-vlm && pip install -q -r requirements.txt
!cd tiny-vlm && python scripts/kaggle_setup.py          # wandb login + generate /kaggle/working/data
!cd tiny-vlm && EXPERIMENTS="baseline blind" SEEDS="0" bash scripts/run_kaggle.sh
```

`run_kaggle.sh` trains each experiment for each seed (multi-GPU through
`accelerate launch` when more than one GPU is visible), evaluates on `test` and
`test_heldout`, then runs the CPU/GPU benchmark. Everything is logged to the
W&B project `tiny-vlm`: training curves, sample tables, eval summaries,
error tables, and the benchmark table.

Kaggle GPUs have no native bf16, so `configs/kaggle/*` use `fp16`.

Single commands:

```bash
python -m src.train configs/kaggle/baseline.yaml train.seed=1        # dotted overrides
accelerate launch --multi_gpu --num_processes 2 -m src.train configs/kaggle/blind.yaml
python -m src.evaluate --checkpoint /kaggle/working/checkpoints/baseline/best.pt --loggers console wandb
python -m src.benchmark --config configs/kaggle/baseline.yaml --checkpoint .../best.pt --loggers console wandb
```

Resume: `train.resume_from=/kaggle/working/checkpoints/<exp>/last.pt`.

## Experiments

| Config | Changes exactly one thing | Question |
|---|---|---|
| `kaggle/baseline` | — | reference |
| `kaggle/blind` | `visual_tokenizer: blind` | how much comes from the language prior alone? |
| `kaggle/causal_mask` | `attention_mask: causal` | does bidirectional visual attention matter? |
| `kaggle/no_rope` | `positional_encoding: none` | can relations be learned without positions? |

## Local

```bash
pip install -r requirements.txt
python generate_data.py                       # -> data/
python -m src.train configs/baseline.yaml train.loggers=[console]
python -m pytest -q
```
