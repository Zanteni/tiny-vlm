"""The benchmark runs end to end on CPU and reports every requested workload."""

import pytest

from tinyvlm.benchmark import COLUMNS, build_reference_model, run_benchmark
from tinyvlm.data import TokenizedSplit
from tinyvlm.model import VLMConfig

pytestmark = pytest.mark.integration


def test_run_benchmark_cpu(tiny_dataset):
    cfg = VLMConfig()
    split = TokenizedSplit.load(tiny_dataset, "val", max_text_len=45)
    rows = run_benchmark(
        cfg,
        split,
        build_reference_model(cfg, None),
        devices=["cpu", "cuda"],
        batch_sizes=[2],
        generators=["naive", "cached"],
        data_pipelines=["device_resident"],
        warmup=0,
        iters=1,
    )
    workloads = {r[2] for r in rows}
    assert workloads == {"generate_naive", "generate_cached", "data_device_resident", "train_step"}
    assert all(len(r) == len(COLUMNS) and r[3] > 0 for r in rows)
    assert {r[0] for r in rows} <= {"cpu", "cuda"}  # cuda silently skipped when unavailable
