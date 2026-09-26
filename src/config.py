"""
TrainConfig (everything VLMConfig isn't: data, optimization, systems
knobs) + a loader that reads configs/baseline.yaml into (VLMConfig,
TrainConfig). Mirrors ELT's nested-dict cfg style, but typed via
dataclasses instead of raw dict access -- catches typos in config keys
at load time instead of failing deep inside train.py.
"""
from dataclasses import dataclass, asdict

import yaml

from .model.builders import VLMConfig


@dataclass
class TrainConfig:
    data_root: str = "data/shapescenes"
    batch_size: int = 64
    num_workers: int = 4

    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1          # effective batch = batch_size * grad_accum_steps

    total_steps: int = 20_000
    eval_every: int = 500
    checkpoint_every: int = 1000
    checkpoint_dir: str = "checkpoints/baseline"
    resume_from: str | None = None    # path to a .pt checkpoint to resume from

    sample_every: int = 500           # how often to log qualitative generate() output
    n_samples: int = 4                # how many val examples to sample each time

    mixed_precision: str = "bf16"      # "no" | "fp16" | "bf16" -- see chat: bf16
                                        # needs no GradScaler (fp32 exponent range)
    use_compile: bool = False          # gate torch.compile -- measure alone, per
                                        # the brief's L3 systems requirement
    seed: int = 0

    wandb_project: str = "tiny-vlm"
    wandb_enabled: bool = True


def load_config(path: str) -> tuple[VLMConfig, TrainConfig]:
    with open(path) as f:
        raw = yaml.safe_load(f)

    model_cfg = VLMConfig(**raw.get("model", {}))
    train_cfg = TrainConfig(**raw.get("train", {}))
    return model_cfg, train_cfg


def save_config(model_cfg: VLMConfig, train_cfg: TrainConfig, path: str):
    """Write the resolved config next to a checkpoint -- so a run is always
    reproducible from its own artifacts, not from whatever baseline.yaml
    happens to say later."""
    raw = {"model": asdict(model_cfg), "train": asdict(train_cfg)}
    with open(path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)