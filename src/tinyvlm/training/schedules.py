"""LR schedules: step -> multiplier of the base LR (used with LambdaLR)."""

import math
from abc import ABC, abstractmethod

from ..registry import Registry

LR_SCHEDULES: Registry[type["LRSchedule"]] = Registry("lr schedule")


class LRSchedule(ABC):
    def __init__(self, total_steps: int, warmup_steps: int = 0, min_lr_ratio: float = 0.0):
        self.total_steps = total_steps
        self.warmup_steps = max(warmup_steps, 1)
        self.min_lr_ratio = min_lr_ratio

    @abstractmethod
    def __call__(self, step: int) -> float: ...


@LR_SCHEDULES.register("constant")
class ConstantSchedule(LRSchedule):
    def __call__(self, step):
        return 1.0


@LR_SCHEDULES.register("cosine")
class WarmupCosineSchedule(LRSchedule):
    """Linear warmup to 1, then cosine decay to min_lr_ratio. Branch-free."""

    def __call__(self, step):
        warm = min(1.0, (step + 1) / self.warmup_steps)
        span = max(self.total_steps - self.warmup_steps, 1)
        progress = min(max((step - self.warmup_steps) / span, 0.0), 1.0)
        cosine = self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
        return warm * cosine
