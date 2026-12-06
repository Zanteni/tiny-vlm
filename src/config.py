"""
TrainConfig + YAML loading into (VLMConfig, TrainConfig).

Configs can inherit: `extends: baseline.yaml` (path relative to the child
file) loads the parent first and overrides it key-by-key within each
section. An ablation is then a few lines that change ONE thing.
Unknown keys fail at load time (dataclass rejects them).
"""
from dataclasses import asdict, dataclass, field, fields
import re
from pathlib import Path

import yaml

from .model.config import VLMConfig

SECTIONS = ("model", "train")


class _Yaml12Loader(yaml.SafeLoader):
    """YAML 1.2 booleans: only true/false. Plain SafeLoader (YAML 1.1) turns
    `mixed_precision: no` into False."""


_Yaml12Loader.yaml_implicit_resolvers = {
    ch: [(tag, rx) for tag, rx in resolvers if tag != "tag:yaml.org,2002:bool"]
    for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Yaml12Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"))


def _yaml_load(text):
    return yaml.load(text, Loader=_Yaml12Loader)


@dataclass
class TrainConfig:
    run_name: str = "baseline"
    data_root: str = "data"
    batch_size: int = 64
    num_workers: int = 2

    # Variant selection -- registry keys
    data_pipeline: str = "device_resident"   # "device_resident" | "dataloader"
    padding: str = "longest"                 # "longest" | "fixed"
    lr_schedule: str = "cosine"              # "cosine" | "constant"
    compile_mode: str = "none"               # "none" | "default" | "reduce-overhead" | "max-autotune"
    sample_generator: str = "cached"         # "cached" | "naive"
    loggers: list = field(default_factory=lambda: ["console", "wandb"])

    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1                # effective batch = batch_size * grad_accum * n_gpus

    total_steps: int = 20_000                # optimizer micro-steps
    log_every: int = 50                      # .item() only here: avoids a GPU sync per step
    eval_every: int = 500
    checkpoint_every: int = 1000
    sample_every: int = 500
    n_samples: int = 8
    checkpoint_dir: str = "checkpoints/baseline"
    resume_from: str | None = None

    mixed_precision: str = "bf16"            # "no" | "fp16" | "bf16"  (Kaggle T4/P100: fp16)
    seed: int = 0

    wandb_project: str = "tiny-vlm"
    wandb_entity: str | None = None
    wandb_tags: list = field(default_factory=list)


def _load_raw(path: Path) -> dict:
    with open(path) as f:
        raw = _yaml_load(f) or {}
    parent = raw.pop("extends", None)
    base = _load_raw(path.parent / parent) if parent else {}
    return {s: {**base.get(s, {}), **raw.get(s, {})} for s in SECTIONS}


# declared field type -> caster. YAML 1.1 reads "1e-3" as a string and
# lists where we want tuples; coercing by the dataclass annotation fixes both.
_CASTERS = {float: float, int: int, tuple: tuple, "float": float, "int": int, "tuple": tuple}


def _coerce(cls, values: dict) -> dict:
    types = {f.name: f.type for f in fields(cls)}
    origin = lambda t: getattr(t, "__origin__", t)       # Tuple[int, ...] -> tuple
    return {k: _CASTERS.get(origin(types.get(k)), lambda v: v)(v) for k, v in values.items()}


def load_config(path: str, overrides: dict | None = None) -> tuple[VLMConfig, TrainConfig]:
    """overrides: {"train": {"lr": 1e-3}, ...} applied last (CLI / sweeps)."""
    raw = _load_raw(Path(path))
    for section, values in (overrides or {}).items():
        raw[section].update(values)
    return VLMConfig(**_coerce(VLMConfig, raw["model"])), TrainConfig(**_coerce(TrainConfig, raw["train"]))


def parse_overrides(pairs: list[str]) -> dict:
    """["train.lr=1e-3", "model.n_layers=6"] -> {"train": {"lr": 0.001}, "model": {"n_layers": 6}}"""
    out = {s: {} for s in SECTIONS}
    for pair in pairs:
        key, value = pair.split("=", 1)
        section, name = key.split(".", 1)
        out[section][name] = _yaml_load(value)
    return out


def config_dict(model_cfg: VLMConfig, train_cfg: TrainConfig) -> dict:
    return {"model": asdict(model_cfg), "train": asdict(train_cfg)}


def save_config(model_cfg: VLMConfig, train_cfg: TrainConfig, path: str):
    """Resolved config next to each checkpoint: a run is reproducible from
    its own artifacts, not from whatever the YAML says later."""
    raw = config_dict(model_cfg, train_cfg)
    raw["model"]["encoder_channels"] = list(raw["model"]["encoder_channels"])
    raw["train"]["betas"] = list(raw["train"]["betas"])
    with open(path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
