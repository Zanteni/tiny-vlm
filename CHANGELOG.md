# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/),
versioning: [SemVer](https://semver.org/).

## [0.2.0] - 2026-12-06

### Added
- Installable package `tinyvlm` (src layout, `pyproject.toml`) with console
  scripts: `tinyvlm-train`, `tinyvlm-eval`, `tinyvlm-bench`, `tinyvlm-generate`, `tinyvlm-data`.
- Blind (no-image) baseline: `visual_tokenizer: blind`.
- KV-cached greedy decoding (`CachedGreedyGenerator`); naive decoding kept as the reference.
- Ablation variants: `attention_mask: causal`, `positional_encoding: none`.
- Evaluation CLI with pluggable metrics (exact match, CER, per-attribute, length accuracy).
- CPU/GPU benchmark CLI with device-aware timers and memory meters.
- Reproducibility: `determinism: fast | strict`, `run_info.json` provenance
  (git commit, dirty flag, versions, data fingerprint, command) per run and in W&B.
- Config inheritance (`extends:`) and dotted CLI overrides.
- Kaggle configs (fp16) and scripts; W&B logging for training, eval and benchmark.
- Unit + integration tests (incl. bitwise reproducibility), CI, ruff, pre-commit.

### Changed
- Architecture refactored around registries and strategy classes (see `docs/architecture.md`).
- Fused QKV projection (same parameter count). **Checkpoints from 0.1.0 are not compatible.**
- RoPE tables and attention masks are precomputed once instead of per forward.
- Device-resident data pipeline with vectorised batching; loss synced every `log_every` steps.

### Fixed
- YAML 1.1 parsing of `no` as `False` and `1e-3` as a string in configs.

## [0.1.0] - 2026-09-26

### Added
- Initial TinyVLM: CNN encoder, prefix-LM decoder with handwritten attention and
  axial RoPE, training loop with checkpoint resume and sample logging.
