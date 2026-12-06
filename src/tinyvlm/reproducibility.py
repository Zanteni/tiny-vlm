"""
Reproducibility: seeding, determinism policy, and run provenance.

A run is reproducible from its own artifacts: every checkpoint directory
gets `run_info.json` (code commit + dirty flag, library/GPU versions, data
fingerprint, exact command) beside the resolved config, and the same
record goes to W&B. Re-running = checkout the commit, same config, same
data fingerprint.

Determinism is a strategy:
  fast   : cudnn.benchmark on -- fastest, run-to-run noise at the last bits
  strict : deterministic algorithms, cudnn.benchmark off -- bitwise
           repeatable on the same hardware/software, somewhat slower
"""

import hashlib
import os
import platform
import random
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch

from .registry import Registry

DETERMINISM: Registry[type["DeterminismPolicy"]] = Registry("determinism policy")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DeterminismPolicy(ABC):
    @abstractmethod
    def apply(self): ...


@DETERMINISM.register("fast")
class FastPolicy(DeterminismPolicy):
    def apply(self):
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)


@DETERMINISM.register("strict")
class StrictPolicy(DeterminismPolicy):
    def apply(self):
        # cuBLAS needs this set before its first use for deterministic GEMMs
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=5, cwd=Path(__file__).resolve().parent
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def file_fingerprint(path: Path) -> str:
    """sha256 (first 16 hex chars) of a file, or 'missing'."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return "missing"


def collect_run_info(data_root: str | None = None) -> dict:
    from . import __version__

    cuda = torch.cuda.is_available()
    return {
        "tinyvlm_version": __version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain") not in ("", "unknown"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else [],
        "platform": platform.platform(),
        # meta.json records the generator seed + split sizes; train.pt is the data itself
        "data_meta_sha": file_fingerprint(Path(data_root or ".") / "meta.json"),
        "data_train_sha": file_fingerprint(Path(data_root or ".") / "train.pt"),
        "command": " ".join(sys.argv),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
