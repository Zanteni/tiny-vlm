"""
Checkpoint I/O. Checkpointer on rank 0, NullCheckpointer elsewhere.
A checkpoint stores model + optimizer + scheduler + TrainState, and the
resolved config is written next to it (<name>.yaml).
"""

import json
import os
from pathlib import Path

import torch

from ..config import load_config, save_config
from ..model.builders import build_model


class Checkpointer:
    def __init__(self, directory: str, model_cfg, train_cfg):
        self.directory = Path(directory)
        self.model_cfg, self.train_cfg = model_cfg, train_cfg

    def save(self, name: str, trainer) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{name}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": trainer.raw_model.state_dict(),
                "optimizer": trainer.optimizer.state_dict(),
                "scheduler": trainer.scheduler.state_dict(),
                "step": trainer.state.step,
                "best_val_loss": trainer.state.best_val_loss,
            },
            tmp,
        )
        os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the old file
        save_config(self.model_cfg, self.train_cfg, str(path.with_suffix(".yaml")))
        return path

    def write_run_info(self, run_info: dict):
        """Provenance record (commit, versions, data fingerprint) for the run."""
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "run_info.json").write_text(json.dumps(run_info, indent=2))


class NullCheckpointer(Checkpointer):
    def __init__(self, *_, **__):
        pass

    def save(self, name, trainer):
        return None

    def write_run_info(self, run_info):
        pass


def restore(path: str, trainer):
    """Resume in place: weights, optimizer, scheduler and TrainState."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    trainer.raw_model.load_state_dict(ckpt["model"])
    trainer.optimizer.load_state_dict(ckpt["optimizer"])
    trainer.scheduler.load_state_dict(ckpt["scheduler"])
    trainer.state.step = ckpt["step"]
    trainer.state.best_val_loss = ckpt["best_val_loss"]


def load_model(checkpoint_path: str, config_path: str | None = None, device="cpu"):
    """-> (model in eval mode, model_cfg, train_cfg). Config defaults to the
    resolved one saved beside the checkpoint."""
    config_path = config_path or str(Path(checkpoint_path).with_suffix(".yaml"))
    model_cfg, train_cfg = load_config(config_path)
    model = build_model(model_cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), model_cfg, train_cfg
