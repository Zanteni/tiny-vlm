"""
CPU vs GPU benchmark of training steps and inference strategies.

    tinyvlm-bench --config configs/kaggle.yaml --devices cpu cuda \
        --batch-sizes 1 32 256 --loggers console wandb
    # with trained weights (realistic generation lengths):
    tinyvlm-bench --checkpoint checkpoints/baseline/best.pt ...

Timing is a strategy picked by device type: GPU kernels launch
asynchronously, so wall-clock time without synchronisation measures only
the launch. CudaEventTimer records events on the stream and synchronises
before reading them; WallClockTimer is exact on CPU.

Note: an untrained model rarely emits <eos>, so without --checkpoint every
generation runs the full max_len steps -- fine for comparing naive vs
cached (same work for both), but not representative of real lengths.
"""

import copy
import statistics

import torch

from ..data import PADDING_POLICIES, TokenizedSplit
from ..inference import GENERATORS
from ..model.builders import build_model
from .timers import MEMORY_METERS, TIMERS, MemoryMeter, Timer
from .workloads import DataPipelineWorkload, GenerationWorkload, TrainStepWorkload, Workload

COLUMNS = ["device", "batch_size", "workload", "ms_median", "ms_p90", "items_per_s", "peak_mem_mb"]


def measure(workload: Workload, timer: Timer, meter: MemoryMeter, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        workload.run()
    meter.reset()
    times = []
    for _ in range(iters):
        timer.start()
        workload.run()
        times.append(timer.stop())
    ms = statistics.median(times)
    return {
        "ms_median": ms,
        "ms_p90": sorted(times)[int(0.9 * (len(times) - 1))],
        "items_per_s": workload.items_per_run / (ms / 1e3),
        "peak_mem_mb": meter.peak_mb(),
    }


def available_devices(requested: list[str]) -> list[torch.device]:
    availability = {"cpu": lambda: True, "cuda": torch.cuda.is_available}
    return [torch.device(d) for d in requested if availability[d]()]


def build_workloads(model, model_cfg, split, device, batch_size, generators, data_pipelines, mixed_precision):
    idx = torch.randint(len(split), (batch_size,))
    batch = split.gather(idx, PADDING_POLICIES.build("longest")).to_device(device)
    # generation first: the train-step workload updates the weights
    workloads = [
        GenerationWorkload(model, batch.images, name, GENERATORS.build(name, model_cfg.max_text_len))
        for name in generators
    ]
    workloads += [
        DataPipelineWorkload(name, split, PADDING_POLICIES.build("longest"), device, batch_size)
        for name in data_pipelines
    ]
    workloads += [TrainStepWorkload(model, batch, mixed_precision, device)]
    return workloads


def build_reference_model(model_cfg, checkpoint):
    torch.manual_seed(0)
    model = build_model(model_cfg)
    if checkpoint:  # composition root: random weights unless a checkpoint is given
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    return model


def run_benchmark(
    model_cfg,
    split: TokenizedSplit,
    reference,
    devices,
    batch_sizes,
    generators,
    data_pipelines,
    mixed_precision="no",
    warmup=3,
    iters=10,
) -> list[tuple]:
    """-> rows matching COLUMNS. `reference` is copied per (device, batch size)."""
    rows = []
    for device in available_devices(devices):
        timer, meter = TIMERS.build(device.type, device), MEMORY_METERS.build(device.type, device)
        for bs in batch_sizes:
            model = copy.deepcopy(reference).to(device)
            for wl in build_workloads(model, model_cfg, split, device, bs, generators, data_pipelines, mixed_precision):
                r = measure(wl, timer, meter, warmup, iters)
                rows.append(
                    (
                        device.type,
                        bs,
                        wl.name,
                        round(r["ms_median"], 3),
                        round(r["ms_p90"], 3),
                        round(r["items_per_s"], 1),
                        r["peak_mem_mb"],
                    )
                )
                print(rows[-1], flush=True)
    return rows
