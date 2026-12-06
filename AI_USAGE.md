# AI Usage

Per the brief: "code you can't explain isn't yours." This document is a
factual log of what AI assistance was used for, to be kept up to date as
work continues — not a one-time disclaimer.

## Process

This project is being built as interview preparation, not a submission —
the goal is understanding every component well enough to question
candidates on it, not to produce a polished repo quickly. Design
decisions were made by Wajdi first (see README.md's decision log and the
open-decisions history); AI assistance was used to:

- Stress-test design reasoning before committing to it (e.g. why bidirectional
  vs causal attention among visual tokens, why 2D axial RoPE, why CNN
  over a ViT-style patch embed)
- Generate first-draft implementations of decisions already made, which
  were then run and verified (see "Verification" below) rather than
  taken on faith
- Port/adapt reusable infrastructure from Wajdi's own separate ELT
  project (Accelerate/W&B trainer scaffolding, RoPE cache math) rather
  than reinventing it — see the specific mapping in chat history
- Surface a code bug during design (a batching/padding bug in the
  original collate_fn draft that would have leaked `<eos>` into decoder
  input for shorter sequences) — caught and fixed before use, not shipped

## What still needs Wajdi's own verification before it counts as understood

- [ ] Walk every line of `src/model/*.py` and be able to derive the
      shape of each intermediate tensor from memory, not from comments
- [ ] Re-derive the mask block matrix and the loss-position indexing
      from scratch, without looking at attention.py/vlm.py
- [x] Confirm `data.py`'s assumed file layout against the REAL
      `generate_data.py` output — verified by generating `--debug` data
      and training/evaluating on it end to end
- [ ] Decide whether the evaluate.py parser's boundary-drift limitation
      (documented in its own module, and in chat) needs the more robust
      DP-based fix before L1 evaluation, or is acceptable as-is
- [ ] Run an actual training job (full data, Kaggle) and confirm loss
      decreases sensibly. So far only a 60+30-step CPU smoke run on the
      200-sample debug split (loss 1.53 -> 0.20, val 0.23) has been observed
- [ ] Walk the refactored abstractions (docs/architecture.md) and be able
      to justify each one, and each remaining `if`, without notes

## Verification performed (not just "looks right")

- `tests/test_attention.py`: handwritten attention vs
  `F.scaled_dot_product_attention`, same mask, max diff ~1e-6 (well under
  the required 1e-5)
- `tests/test_shapes.py`: full pipeline shape contract, param budget,
  collate_fn padding correctness
- A synthetic end-to-end smoke test (forward -> masked loss -> backward)
  and a 3-step training run against a dummy dataset, confirming train.py's
  plumbing (checkpointing, validation, config snapshotting) actually
  executes, not just imports cleanly

## Session: polymorphic refactor + missing pieces

Requested by Wajdi: continue the project with polymorphism rather than
if/else, a UML design to justify the structure, optimized training and
inference, training on Kaggle with results logged to W&B. AI (Claude Code)
drafted:

- `docs/architecture.md` (UML class/sequence diagrams + rationale), written
  before the code
- The refactor into registries + strategies (VisualTokenizer,
  PositionalEncoding, AttentionMask, KVCache, Generator, BatchSource,
  PaddingPolicy, LRSchedule, Callback, Logger, Metric, Timer)
- New features: blind baseline, KV-cached generation, eval CLI, CPU/GPU
  benchmark, config inheritance, Kaggle scripts

Verified by running, not by reading:
- 26 tests, including: cached == naive token-for-token for every model
  variant; cached per-step logits == teacher-forced forward (1e-4);
  precomputed AxialRoPE == the original reference implementation;
  attention == SDPA (1e-5); sampler shards disjoint across ranks
- Param count unchanged by the fused-QKV change (2,392,891)
- End-to-end smoke run: train -> resume -> evaluate -> benchmark
- Two config bugs found while smoke-testing and fixed: YAML 1.1 parsing
  `no` as False and `1e-3` as a string

## Session: library packaging + reproducibility

Requested by Wajdi: make the repo structured as a professional, installable,
reproducible library. AI (Claude Code) drafted the src-layout package
(`pyproject.toml`, console scripts), the split into subpackages, the
reproducibility module (determinism policy, `run_info.json` provenance),
integration tests, CI, ruff/pre-commit config, Makefile and changelog.

Verified by running: 30 tests pass, including an integration test showing two
strict-determinism runs with the same seed produce bitwise-identical weights
(and a different seed does not). This found a real bug from the previous
session, which is now fixed: the LR scheduler stepped before the optimizer,
skipping the first LR value. The RLS generator was moved to
`src/tinyvlm/data/shapescenes.py` with only its `main()` signature changed
(accepts argv); generation logic, seed and splits are untouched.
