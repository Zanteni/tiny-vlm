"""
Trainer: owns the step loop and nothing else. What to optimise (Objective),
where batches come from (BatchSource), how LR evolves (LRSchedule), and
what happens around steps (Callbacks, Logger) are all injected.
"""

from dataclasses import dataclass

import torch
from accelerate import Accelerator

from ..data import BatchSource
from .callbacks import Callback
from .loggers import Logger
from .objectives import Objective


@dataclass
class TrainState:
    step: int = 0  # completed optimizer micro-steps
    best_val_loss: float = float("inf")


class Trainer:
    def __init__(
        self,
        *,
        model,
        raw_model,
        optimizer,
        scheduler,
        objective: Objective,
        train_source: BatchSource,
        val_source: BatchSource,
        accelerator: Accelerator,
        callbacks: list[Callback],
        logger: Logger,
        total_steps: int,
        grad_clip_norm: float,
        state: TrainState | None = None,
    ):
        self.model, self.raw_model = model, raw_model
        self.optimizer, self.scheduler = optimizer, scheduler
        self.objective = objective
        self.train_source, self.val_source = train_source, val_source
        self.accelerator = accelerator
        self.callbacks, self.logger = callbacks, logger
        self.total_steps, self.grad_clip_norm = total_steps, grad_clip_norm
        self.state = state or TrainState()
        device = accelerator.device
        self._loss_sum = torch.zeros((), device=device)  # running loss stays ON DEVICE
        self._loss_count = torch.zeros((), device=device)

    # ---- loop -------------------------------------------------------------
    def fit(self):
        batches = self.train_source.forever()
        self.model.train()
        while self.state.step < self.total_steps:
            self.train_step(next(batches))
            self.state.step += 1
            for cb in self.callbacks:
                cb.on_step_end(self)
        for cb in self.callbacks:
            cb.on_train_end(self)
        self.logger.close()

    def train_step(self, batch):
        acc = self.accelerator
        with acc.accumulate(self.model):
            with acc.autocast():
                out = self.objective(self.model, batch)
            acc.backward(out.loss)
            if acc.sync_gradients:  # Accelerate's API: real optimizer step boundary
                acc.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.optimizer.step()
                self.scheduler.step()  # after optimizer.step(), or LR value 0 is skipped
                self.optimizer.zero_grad(set_to_none=True)
        self._loss_sum += out.loss.detach()
        self._loss_count += 1
        return out

    def pop_running_loss(self) -> float:
        """Mean train loss since last call, averaged over ranks. One sync."""
        stats = self.accelerator.reduce(torch.stack([self._loss_sum, self._loss_count]), "sum")
        self._loss_sum.zero_()
        self._loss_count.zero_()
        return (stats[0] / stats[1].clamp_min(1)).item()

    # ---- evaluation -------------------------------------------------------
    @torch.no_grad()
    def validate(self) -> float:
        """Exact token-weighted val loss over the full split, all ranks."""
        self.model.eval()
        device = self.accelerator.device
        totals = torch.zeros(2, device=device)
        for batch in self.val_source.epoch():
            with self.accelerator.autocast():
                out = self.objective(self.model, batch)
            totals += torch.stack([out.loss_sum.float(), out.n_tokens.float()])
        totals = self.accelerator.reduce(totals, "sum")
        self.model.train()
        return (totals[0] / totals[1]).item()
