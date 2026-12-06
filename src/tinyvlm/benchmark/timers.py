"""
Device-specific measurement, chosen by device type from a registry.

GPU kernels launch asynchronously, so wall-clock time without
synchronisation measures only the launch. CudaEventTimer records events on
the stream and synchronises before reading them; WallClockTimer is exact
on CPU.
"""

import time
from abc import ABC, abstractmethod

import torch

from ..registry import Registry

TIMERS: Registry[type["Timer"]] = Registry("timer")
MEMORY_METERS: Registry[type["MemoryMeter"]] = Registry("memory meter")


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
        torch.cuda.synchronize(self.device)  # don't time queued earlier work
        self.begin = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.begin.record()

    def stop(self):
        self.end.record()
        torch.cuda.synchronize(self.device)  # wait for the GPU to actually finish
        return self.begin.elapsed_time(self.end)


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
        return round(torch.cuda.max_memory_allocated(self.device) / 2**20, 1)
