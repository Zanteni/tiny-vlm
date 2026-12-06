"""
CPU vs GPU benchmark of training steps and inference strategies.

    python -m src.benchmark --config configs/kaggle.yaml --devices cpu cuda \
        --batch-sizes 1 32 256 --loggers console wandb
    # with trained weights (realistic generation lengths):
    python -m src.benchmark --checkpoint checkpoints/baseline/best.pt ...

Timing is a strategy picked by device type: GPU kernels launch
asynchronously, so wall-clock time without synchronisation measures only
the launch. CudaEventTimer records events on the stream and synchronises
before reading them; WallClockTimer is exact on CPU.

Note: an untrained model rarely emits <eos>, so without --checkpoint every
generation runs the full max_len steps -- fine for comparing naive vs
cached (same work for both), but not representative of real lengths.
"""
import argparse
import copy
import statistics
import time
from abc import ABC, abstractmethod

import torch

from .config import config_dict, load_config
from .data import BATCH_SOURCES, PADDING_POLICIES, TokenizedSplit
from .inference import GENERATORS, Generator
from .model.builders import build_model
from .registry import Registry
from .training.loggers import build_logger
from .training.objectives import NextTokenCrossEntropy

TIMERS: Registry[type["Timer"]] = Registry("timer")
MEMORY_METERS: Registry[type["MemoryMeter"]] = Registry("memory meter")


# ------------------------------------------------------------------ timers
class Timer(ABC):
    def __init__(self, device: torch.device):
        self.device = device

    @abstractmethod
    def start(self): ...

    @abstractmethod
    def stop(self) -> float:
        """elapsed milliseconds since start()"""


@TIMERS.register("cpu")
class WallClockTimer(Timer):
    def start(self):
        self.t0 = time.perf_counter()

    def stop(self):
        return (time.perf_counter() - self.t0) * 1e3


@TIMERS.register("cuda")
class CudaEventTimer(Timer):
    def start(self):
        torch.cuda.synchronize(self.device)          # don't time queued earlier work
        self.begin = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.begin.record()

    def stop(self):
        self.end.record()
        torch.cuda.synchronize(self.device)          # wait for the GPU to actually finish
        return self.begin.elapsed_time(self.end)


# ------------------------------------------------------------ memory meters
class MemoryMeter(ABC):
    def __init__(self, device: torch.device):
        self.device = device

    @abstractmethod
    def reset(self): ...

    @abstractmethod
    def peak_mb(self) -> float | None: ...


@MEMORY_METERS.register("cpu")
class NullMemoryMeter(MemoryMeter):
    def reset(self):
        pass

    def peak_mb(self):
        return None


@MEMORY_METERS.register("cuda")
class CudaMemoryMeter(MemoryMeter):
    def reset(self):
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak_mb(self):
        return round(torch.cuda.max_memory_allocated(self.device) / 2 ** 20, 1)


# --------------------------------------------------------------- workloads
class Workload(ABC):
    name: str
    items_per_run: int

    @abstractmethod
    def run(self): ...


class TrainStepWorkload(Workload):
    """forward + backward + optimizer step on a fixed device-resident batch."""

    def __init__(self, model, batch, mixed_precision: str, device):
        self.name, self.items_per_run = "train_step", len(batch)
        self.model, self.batch = model.train(), batch
        self.objective = NextTokenCrossEntropy(model.n_visual)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device.type == "cuda")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}[mixed_precision]
        self.autocast = lambda: torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32)

    def run(self):
        with self.autocast():
            out = self.objective(self.model, self.batch)
        out.loss.backward()       # fp16 grads unscaled here: fine for timing, not for training
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)


class GenerationWorkload(Workload):
    def __init__(self, model, images, generator_name: str, generator: Generator):
        self.name, self.items_per_run = f"generate_{generator_name}", images.shape[0]
        self.model, self.images, self.generator = model, images, generator

    def run(self):
        self.generator.generate(self.model, self.images)


class DataPipelineWorkload(Workload):
    """Time to produce one device-ready batch -- isolates input overhead."""

    def __init__(self, source_name, split, padding, device, batch_size):
        self.name, self.items_per_run = f"data_{source_name}", batch_size
        self.source = BATCH_SOURCES.build(source_name, split, padding, device, batch_size,
                                          shuffle=True, drop_last=True, num_workers=2)
        self.stream = self.source.forever()

    def run(self):
        next(self.stream)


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
    return {"ms_median": ms, "ms_p90": sorted(times)[int(0.9 * (len(times) - 1))],
            "items_per_s": workload.items_per_run / (ms / 1e3), "peak_mem_mb": meter.peak_mb()}


# ------------------------------------------------------------------- main
def available_devices(requested: list[str]) -> list[torch.device]:
    availability = {"cpu": lambda: True, "cuda": torch.cuda.is_available}
    return [torch.device(d) for d in requested if availability[d]()]


def build_workloads(model, model_cfg, split, device, batch_size, args):
    idx = torch.randint(len(split), (batch_size,))
    batch = split.gather(idx, PADDING_POLICIES.build("longest")).to_device(device)
    # generation first: the train-step workload updates the weights
    workloads = [GenerationWorkload(model, batch.images, name, GENERATORS.build(name, model_cfg.max_text_len))
                 for name in args.generators]
    workloads += [DataPipelineWorkload(name, split, PADDING_POLICIES.build("longest"), device, batch_size)
                  for name in args.data_pipelines]
    workloads += [TrainStepWorkload(model, batch, args.mixed_precision, device)]
    return workloads


def build_reference_model(model_cfg, checkpoint):
    torch.manual_seed(0)
    model = build_model(model_cfg)
    if checkpoint:   # composition root: random weights unless a checkpoint is given
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 256])
    parser.add_argument("--generators", nargs="+", default=GENERATORS.names())
    parser.add_argument("--data-pipelines", nargs="+", default=BATCH_SOURCES.names())
    parser.add_argument("--mixed-precision", default="no", choices=["no", "fp16", "bf16"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--split", default="val")
    parser.add_argument("--loggers", nargs="+", default=["console"])
    args = parser.parse_args()

    model_cfg, train_cfg = load_config(args.config)
    split = TokenizedSplit.load(train_cfg.data_root, args.split, model_cfg.max_text_len)
    reference = build_reference_model(model_cfg, args.checkpoint)

    logger = build_logger(args.loggers, run_name=f"bench-{train_cfg.run_name}", project=train_cfg.wandb_project,
                          entity=train_cfg.wandb_entity, job_type="benchmark", tags=["benchmark"],
                          config={**config_dict(model_cfg, train_cfg), "bench": vars(args)})
    rows = []
    for device in available_devices(args.devices):
        timer, meter = TIMERS.build(device.type, device), MEMORY_METERS.build(device.type, device)
        for bs in args.batch_sizes:
            model = copy.deepcopy(reference).to(device)
            for wl in build_workloads(model, model_cfg, split, device, bs, args):
                r = measure(wl, timer, meter, args.warmup, args.iters)
                rows.append((device.type, bs, wl.name, round(r["ms_median"], 3), round(r["ms_p90"], 3),
                             round(r["items_per_s"], 1), r["peak_mem_mb"]))
                print(rows[-1], flush=True)
    logger.log_table("benchmark", ["device", "batch_size", "workload", "ms_median", "ms_p90",
                                   "items_per_s", "peak_mem_mb"], rows, step=0)
    logger.close()


if __name__ == "__main__":
    main()
