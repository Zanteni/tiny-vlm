"""
Callbacks (Observer). The trainer runs a step, then notifies each callback;
each periodic concern is its own class instead of an `if step % N` block
in the loop. Steps are counted as COMPLETED optimizer micro-steps, so a
checkpoint saved at step s resumes exactly at step s.
"""
from abc import ABC, abstractmethod

import torch

from ..data import IGNORE_INDEX
from ..inference import Generator
from ..tokenizer import decode
from .checkpoint import Checkpointer


class Callback(ABC):
    def on_step_end(self, trainer):
        pass

    def on_train_end(self, trainer):
        pass


class PeriodicCallback(Callback):
    """Template: fire `run` every `every` completed steps."""

    def __init__(self, every: int):
        self.every = max(every, 1)

    def on_step_end(self, trainer):
        if trainer.state.step % self.every == 0:
            self.run(trainer)

    @abstractmethod
    def run(self, trainer): ...


class TrainLossLogger(PeriodicCallback):
    """Reads the on-device running loss -> ONE host sync per `every` steps."""

    def run(self, trainer):
        loss = trainer.pop_running_loss()
        trainer.logger.log({"train/loss": loss, "train/lr": trainer.scheduler.get_last_lr()[0]},
                           trainer.state.step)


class Validation(PeriodicCallback):
    def __init__(self, every: int, checkpointer: Checkpointer):
        super().__init__(every)
        self.checkpointer = checkpointer

    def run(self, trainer):
        val_loss = trainer.validate()
        trainer.logger.log({"val/loss": val_loss}, trainer.state.step)
        if val_loss < trainer.state.best_val_loss:      # genuine data-dependent decision
            trainer.state.best_val_loss = val_loss
            self.checkpointer.save("best", trainer)
            trainer.logger.log_summary({"best_val_loss": val_loss, "best_step": trainer.state.step})


class PeriodicCheckpoint(PeriodicCallback):
    def __init__(self, every: int, checkpointer: Checkpointer):
        super().__init__(every)
        self.checkpointer = checkpointer

    def run(self, trainer):
        self.checkpointer.save("last", trainer)       # rolling: resume point, bounded disk use


class FinalCheckpoint(Callback):
    def __init__(self, checkpointer: Checkpointer):
        self.checkpointer = checkpointer

    def on_train_end(self, trainer):
        self.checkpointer.save("final", trainer)


class SampleLogger(PeriodicCallback):
    """Qualitative check through the REAL inference path: loss can fall while
    output stays garbage (e.g. a masking bug) -- this would catch it."""

    def __init__(self, every: int, generator: Generator, n_samples: int):
        super().__init__(every)
        self.generator, self.n_samples = generator, n_samples
        self._batch = None

    def run(self, trainer):
        self._batch = self._batch or next(iter(trainer.val_source.epoch()))
        images = self._batch.images[:self.n_samples]
        targets = self._batch.targets[:self.n_samples]
        pred_ids = self.generator.generate(trainer.raw_model, images)
        rows = [
            (decode(t[t != IGNORE_INDEX].tolist()), decode(p.tolist()))
            for t, p in zip(targets.cpu(), pred_ids.cpu())
        ]
        rows = [(t, p, t == p) for t, p in rows]
        trainer.logger.log_table("samples", ["target", "prediction", "exact"], rows, trainer.state.step)
        trainer.logger.log({"samples/exact_match": sum(r[2] for r in rows) / len(rows)}, trainer.state.step)
