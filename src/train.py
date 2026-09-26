"""
Training loop. Adapted from the ELT repo's BaseTrainer pattern (Accelerate
+ W&B + bf16 autocast + gradient accumulation + fused AdamW + gated
torch.compile) -- see chat: this is infrastructure, not the subject, so
it's reused rather than redesigned.

Differences from ELT's trainer: no EMA, no diffusion-specific scheduling --
this is a plain next-token cross-entropy loop with ignore_index masking.
"""
import os
import random

import torch
import torch.nn.functional as F
import numpy as np
import wandb
from accelerate import Accelerator
from torch.utils.data import DataLoader

from .config import load_config, save_config
from .model.builders import build_model
from .data import ShapeScenesDataset, collate_fn, IGNORE_INDEX
from .tokenizer import decode


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, train_cfg):
    return torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        betas=tuple(train_cfg.betas),
        weight_decay=train_cfg.weight_decay,
        fused=torch.cuda.is_available(),   # ELT pattern: free kernel-fusion win on
                                             # GPU, correct fallback on CPU
    )


def build_loader(model_cfg, train_cfg, split, shuffle):
    dataset = ShapeScenesDataset(train_cfg.data_root, split)
    return DataLoader(
        dataset,
        batch_size=train_cfg.batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=train_cfg.num_workers,
        pin_memory=torch.cuda.is_available(),        # ELT pattern
        persistent_workers=(train_cfg.num_workers > 0),
        collate_fn=collate_fn,
    )


def compute_loss(model, images, decoder_input, targets):
    logits = model(images, decoder_input)             # (B, n_visual+L_max, 27)
    pred = logits[:, model.n_visual - 1:, :]           # (B, L_max+1, 27)
    loss = F.cross_entropy(
        pred.reshape(-1, pred.shape[-1]),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    return loss


@torch.no_grad()
def validate(model, loader, accelerator):
    model.eval()
    total_loss, n_batches = 0.0, 0
    for images, decoder_input, targets in loader:
        loss = compute_loss(model, images, decoder_input, targets)
        total_loss += accelerator.gather(loss.detach()).mean().item()
        n_batches += 1
    model.train()
    return total_loss / max(n_batches, 1)


def save_checkpoint(path, model, optimizer, step, best_val_loss, model_cfg, train_cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
    }, path)
    save_config(model_cfg, train_cfg, path.replace(".pt", ".yaml"))


@torch.no_grad()
def log_samples(model, val_loader, accelerator, wandb_enabled, step, n_samples):
    """
    Qualitative check: run the model's OWN generate() (uncached greedy,
    same code path as real inference) on a few val images and compare
    against ground truth. Loss can go down while output stays garbage
    (e.g. if the loss masking has a subtle bug) -- this is the check
    that would actually catch that.
    """
    model.eval()
    images, _, targets = next(iter(val_loader))
    images, targets = images[:n_samples], targets[:n_samples]

    gen_ids = accelerator.unwrap_model(model).generate(images, max_len=45)

    rows = []
    for i in range(images.shape[0]):
        pred_word = decode(gen_ids[i].tolist())
        true_ids = [t.item() for t in targets[i] if t.item() != IGNORE_INDEX]
        true_word = decode(true_ids)
        rows.append((true_word, pred_word))

    if accelerator.is_main_process:
        if wandb_enabled:
            table = wandb.Table(columns=["target", "prediction"], data=rows)
            wandb.log({"samples": table, "step": step})
        else:
            print(f"[step {step}] samples: {rows}")

    model.train()


def train(config_path: str):
    model_cfg, train_cfg = load_config(config_path)
    set_seed(train_cfg.seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=train_cfg.grad_accum_steps,
        mixed_precision=train_cfg.mixed_precision,     # ELT pattern: bf16 on the
                                                         # Accelerator, no manual GradScaler
    )
    device = accelerator.device

    model = build_model(model_cfg).to(device)
    optimizer = build_optimizer(model, train_cfg)
    train_loader = build_loader(model_cfg, train_cfg, "train", shuffle=True)
    val_loader = build_loader(model_cfg, train_cfg, "val", shuffle=False)

    start_step = 0
    best_val_loss = float("inf")
    if train_cfg.resume_from:
        ckpt = torch.load(train_cfg.resume_from, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val_loss = ckpt.get("best_val_loss", float("inf"))

    model, optimizer, train_loader, val_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader
    )
    raw_model = accelerator.unwrap_model(model)   # grab this BEFORE compiling,
                                                    # so checkpoints save the
                                                    # uncompiled state_dict (ELT gotcha)

    if train_cfg.use_compile:
        model = torch.compile(model)

    if accelerator.is_main_process and train_cfg.wandb_enabled:
        wandb.init(project=train_cfg.wandb_project, config={
            "model": model_cfg.__dict__, "train": train_cfg.__dict__,
        })

    step = start_step
    train_iter = iter(train_loader)

    while step < train_cfg.total_steps:
        try:
            images, decoder_input, targets = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, decoder_input, targets = next(train_iter)

        with accelerator.accumulate(model):
            with accelerator.autocast():
                loss = compute_loss(model, images, decoder_input, targets)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad()

        if accelerator.is_main_process and train_cfg.wandb_enabled:
            wandb.log({"train/loss": loss.item(), "step": step})

        if step > 0 and step % train_cfg.eval_every == 0:
            val_loss = validate(model, val_loader, accelerator)
            if accelerator.is_main_process:
                if train_cfg.wandb_enabled:
                    wandb.log({"val/loss": val_loss, "step": step})
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        f"{train_cfg.checkpoint_dir}/best.pt",
                        raw_model, optimizer, step, best_val_loss, model_cfg, train_cfg,
                    )

        if step > 0 and step % train_cfg.sample_every == 0:
            log_samples(model, val_loader, accelerator, train_cfg.wandb_enabled,
                        step, train_cfg.n_samples)

        if accelerator.is_main_process and step > 0 and step % train_cfg.checkpoint_every == 0:
            save_checkpoint(
                f"{train_cfg.checkpoint_dir}/step_{step}.pt",
                raw_model, optimizer, step, best_val_loss, model_cfg, train_cfg,
            )

        step += 1

    if accelerator.is_main_process:
        save_checkpoint(
            f"{train_cfg.checkpoint_dir}/final.pt",
            raw_model, optimizer, step, best_val_loss, model_cfg, train_cfg,
        )


if __name__ == "__main__":
    import sys
    train(sys.argv[1] if len(sys.argv) > 1 else "configs/baseline.yaml")