"""Training objectives: (model, batch) -> LossOutput."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..data import IGNORE_INDEX, Batch


@dataclass
class LossOutput:
    loss: torch.Tensor        # mean over target tokens (what we backprop)
    loss_sum: torch.Tensor    # sum over target tokens  (for exact token-weighted averages)
    n_tokens: torch.Tensor


class Objective(ABC):
    @abstractmethod
    def __call__(self, model, batch: Batch) -> LossOutput: ...


class NextTokenCrossEntropy(Objective):
    """The last visual slot predicts letter 0, text slot t predicts t+1,
    the last text slot predicts <eos>; padding targets are ignored."""

    def __init__(self, n_visual: int):
        self.n_visual = n_visual     # passed in: DDP/compile wrappers hide model attributes

    def __call__(self, model, batch):
        logits = model(batch.images, batch.decoder_input)          # (B, n_visual+L, V)
        pred = logits[:, self.n_visual - 1:, :]                     # (B, L+1, V)
        loss_sum = F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(),
                                   batch.targets.reshape(-1),
                                   ignore_index=IGNORE_INDEX, reduction="sum")
        n_tokens = (batch.targets != IGNORE_INDEX).sum()
        return LossOutput(loss_sum / n_tokens, loss_sum.detach(), n_tokens)
