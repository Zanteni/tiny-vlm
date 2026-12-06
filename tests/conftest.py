"""Shared fixtures. `tiny_dataset` generates a small ShapeScenes split once
per session with the official generator (same code path as real data)."""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory) -> Path:
    from tinyvlm.data.shapescenes import main as generate

    root = tmp_path_factory.mktemp("data")
    generate(["--out-dir", str(root), "--train-n", "128", "--val-n", "64", "--test-n", "32", "--heldout-n", "32"])
    return root
