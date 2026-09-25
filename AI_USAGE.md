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
- [ ] Confirm `data.py`'s assumed file layout against the REAL
      `generate_data.py` output (currently unverified — see data.py's
      docstring) and fix if it differs
- [ ] Decide whether the evaluate.py parser's boundary-drift limitation
      (documented in its own module, and in chat) needs the more robust
      DP-based fix before L1 evaluation, or is acceptable as-is
- [ ] Run an actual training job and confirm loss decreases sensibly
      (everything verified so far is shape/plumbing correctness on
      synthetic/dummy data — no real training signal has been observed yet)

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