"""End to end on generated data: train -> checkpoint -> resume -> evaluate,
plus reproducibility (same seed + strict determinism => identical run)."""

import json

import pytest
import torch

from tests.conftest import REPO_ROOT
from tinyvlm.cli.evaluate import main as evaluate_cli
from tinyvlm.config import parse_overrides
from tinyvlm.training import train

pytestmark = pytest.mark.integration
CONFIG = str(REPO_ROOT / "configs" / "baseline.yaml")


def _overrides(data_root, ckpt_dir, **extra):
    pairs = [
        f"train.data_root={data_root}",
        f"train.checkpoint_dir={ckpt_dir}",
        "train.loggers=[console]",
        "train.mixed_precision=no",
        "train.determinism=strict",
        "train.batch_size=16",
        "train.total_steps=12",
        "train.warmup_steps=2",
        "train.log_every=4",
        "train.eval_every=6",
        "train.checkpoint_every=6",
        "train.sample_every=12",
        "train.n_samples=2",
        "train.lr=1e-3",
        *(f"train.{k}={v}" for k, v in extra.items()),
    ]
    return parse_overrides(pairs)


def _weights(trainer):
    return torch.cat([p.detach().flatten().cpu() for p in trainer.raw_model.parameters()])


def test_train_writes_artifacts(tiny_dataset, tmp_path):
    trainer = train(CONFIG, _overrides(tiny_dataset, tmp_path / "ckpt"))
    assert trainer.state.step == 12
    for name in ["best.pt", "best.yaml", "last.pt", "final.pt", "run_info.json"]:
        assert (tmp_path / "ckpt" / name).exists(), name
    info = json.loads((tmp_path / "ckpt" / "run_info.json").read_text())
    assert {"git_commit", "torch", "data_meta_sha", "command"} <= info.keys()
    assert info["data_meta_sha"] != "missing"


def test_same_seed_is_bitwise_reproducible(tiny_dataset, tmp_path):
    a = train(CONFIG, _overrides(tiny_dataset, tmp_path / "a"))
    b = train(CONFIG, _overrides(tiny_dataset, tmp_path / "b"))
    c = train(CONFIG, _overrides(tiny_dataset, tmp_path / "c", seed=1))
    assert torch.equal(_weights(a), _weights(b))
    assert not torch.equal(_weights(a), _weights(c))


def test_resume_continues_from_checkpoint(tiny_dataset, tmp_path):
    train(CONFIG, _overrides(tiny_dataset, tmp_path / "ckpt"))
    resumed = train(
        CONFIG, _overrides(tiny_dataset, tmp_path / "ckpt2", total_steps=18, resume_from=tmp_path / "ckpt" / "last.pt")
    )
    assert resumed.state.step == 18


def test_evaluate_cli(tiny_dataset, tmp_path):
    train(CONFIG, _overrides(tiny_dataset, tmp_path / "ckpt"))
    out = tmp_path / "eval.json"
    evaluate_cli(
        [
            "--checkpoint",
            str(tmp_path / "ckpt" / "best.pt"),
            "--data-root",
            str(tiny_dataset),
            "--output",
            str(out),
            "--n-errors",
            "0",
        ]
    )
    summary = json.loads(out.read_text())
    assert {"test/exact_match", "test_heldout/cer", "test/attr/size1"} <= summary.keys()
