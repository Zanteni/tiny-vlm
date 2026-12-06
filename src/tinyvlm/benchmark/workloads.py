"""Benchmark workloads: one unit of work each, timed by the runner."""

from abc import ABC, abstractmethod

import torch

from ..data import BATCH_SOURCES
from ..inference import Generator
from ..training.objectives import NextTokenCrossEntropy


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
        out.loss.backward()  # fp16 grads unscaled here: fine for timing, not for training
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
        self.source = BATCH_SOURCES.build(
            source_name, split, padding, device, batch_size, shuffle=True, drop_last=True, num_workers=2
        )
        self.stream = self.source.forever()

    def run(self):
        next(self.stream)
