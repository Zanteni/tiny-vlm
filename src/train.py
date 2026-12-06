"""
Training entry point = composition root. This is the one place that turns
config strings into objects (registry lookups) and decides rank-dependent
wiring; everything it builds is then used through its abstract interface.

    # single GPU / CPU
    python -m src.train configs/kaggle.yaml
    # Kaggle 2x T4
    accelerate launch --multi_gpu --num_processes 2 -m src.train configs/kaggle.yaml
    # one-off overrides
    python -m src.train configs/blind.yaml train.lr=1e-3 train.seed=1
"""
import argparse
import random

import numpy as np
import torch
from accelerate import Accelerator

from .config import config_dict, load_config, parse_overrides
from .data import BATCH_SOURCES, PADDING_POLICIES, TokenizedSplit
from .inference import GENERATORS
from .model.builders import build_model
from .registry import Registry
from .training.callbacks import (FinalCheckpoint, PeriodicCheckpoint, SampleLogger,
                                 TrainLossLogger, Validation)
from .training.checkpoint import Checkpointer, NullCheckpointer, restore
from .training.loggers import NullLogger, build_logger
from .training.objectives import NextTokenCrossEntropy
from .training.schedules import LR_SCHEDULES
from .training.trainer import Trainer

COMPILERS: Registry = Registry("compile mode")
COMPILERS.register("none")(lambda model: model)
for _mode in ("default", "reduce-overhead", "max-autotune"):
    COMPILERS.register(_mode)(lambda model, _m=_mode: torch.compile(model, mode=_m))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, cfg):
    # no weight decay on biases / norms / embeddings-as-vectors (all 1-D params)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=tuple(cfg.betas),
        fused=torch.cuda.is_available(),
    )


def build_scheduler(optimizer, cfg):
    optimizer_steps = max(cfg.total_steps // cfg.grad_accum_steps, 1)
    schedule = LR_SCHEDULES.build(cfg.lr_schedule, optimizer_steps,
                                  cfg.warmup_steps // cfg.grad_accum_steps, cfg.min_lr_ratio)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def build_source(cfg, model_cfg, split, accelerator, shuffle):
    return BATCH_SOURCES.build(
        cfg.data_pipeline,
        TokenizedSplit.load(cfg.data_root, split, model_cfg.max_text_len),
        PADDING_POLICIES.build(cfg.padding, model_cfg.max_text_len),
        accelerator.device, cfg.batch_size,
        shuffle=shuffle, drop_last=shuffle,
        rank=accelerator.process_index, world_size=accelerator.num_processes,
        seed=cfg.seed, num_workers=cfg.num_workers,
    )


def build_callbacks(cfg, model_cfg, checkpointer, is_main):
    # collective callbacks: must run on every rank (they all-reduce)
    callbacks = [
        TrainLossLogger(cfg.log_every),
        Validation(cfg.eval_every, checkpointer),
    ]
    if is_main:  # composition-root decision: rank-0-only work
        callbacks += [
            PeriodicCheckpoint(cfg.checkpoint_every, checkpointer),
            SampleLogger(cfg.sample_every, GENERATORS.build(cfg.sample_generator, model_cfg.max_text_len),
                         cfg.n_samples),
            FinalCheckpoint(checkpointer),
        ]
    return callbacks


def train(config_path: str, overrides: dict | None = None):
    model_cfg, cfg = load_config(config_path, overrides)
    set_seed(cfg.seed)
    accelerator = Accelerator(gradient_accumulation_steps=cfg.grad_accum_steps,
                              mixed_precision=cfg.mixed_precision)
    is_main = accelerator.is_main_process

    model = build_model(model_cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    model, optimizer = accelerator.prepare(model, optimizer)
    raw_model = accelerator.unwrap_model(model)       # before compile: checkpoints stay uncompiled
    model = COMPILERS.build(cfg.compile_mode, model)

    logger = build_logger(cfg.loggers, run_name=cfg.run_name, project=cfg.wandb_project,
                          entity=cfg.wandb_entity, tags=cfg.wandb_tags,
                          config=config_dict(model_cfg, cfg)) if is_main else NullLogger()
    checkpointer = (Checkpointer if is_main else NullCheckpointer)(cfg.checkpoint_dir, model_cfg, cfg)

    n_params = sum(p.numel() for p in raw_model.parameters())
    logger.log_summary({"n_params": n_params})

    trainer = Trainer(
        model=model, raw_model=raw_model, optimizer=optimizer, scheduler=scheduler,
        objective=NextTokenCrossEntropy(raw_model.n_visual),
        train_source=build_source(cfg, model_cfg, "train", accelerator, shuffle=True),
        val_source=build_source(cfg, model_cfg, "val", accelerator, shuffle=False),
        accelerator=accelerator,
        callbacks=build_callbacks(cfg, model_cfg, checkpointer, is_main),
        logger=logger, total_steps=cfg.total_steps, grad_clip_norm=cfg.grad_clip_norm,
    )
    if cfg.resume_from:
        restore(cfg.resume_from, trainer)
    trainer.fit()
    return trainer


def main():
    parser = argparse.ArgumentParser(description="Train TinyVLM")
    parser.add_argument("config", nargs="?", default="configs/baseline.yaml")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. train.lr=1e-3")
    args = parser.parse_args()
    train(args.config, parse_overrides(args.overrides))


if __name__ == "__main__":
    main()
