"""
Decoding strategies (Template Method).

Generator.generate owns the shared loop: pick the next token, freeze rows
that already emitted <eos>, stop when every row is done, restore the
model's train/eval mode. Subclasses only define how to START (prefill)
and how to ADVANCE (step):

  naive  : recompute the full [visual ++ generated] sequence each step.
           Kept deliberately -- it is the correctness oracle for `cached`
           and the baseline in benchmark.py.
  cached : run the visual prefix once into a preallocated StaticKVCache,
           then feed exactly one new token per step.
"""
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from ..model.kv_cache import KVCache
from ..model.vlm import TinyVLM
from ..registry import Registry

GENERATORS: Registry[type["Generator"]] = Registry("generator")


@contextmanager
def eval_mode(model: torch.nn.Module):
    """Run in eval mode (BatchNorm running stats, no dropout), then restore."""
    was_training = model.training
    model.eval()
    try:
        yield model
    finally:
        model.train(was_training)


class Generator(ABC):
    def __init__(self, max_len: int = 45):
        self.max_len = max_len

    @abstractmethod
    def prefill(self, model: TinyVLM, images) -> tuple[torch.Tensor, object]:
        """-> (logits for the first letter (B, V), decoding state)."""

    @abstractmethod
    def step(self, model: TinyVLM, state, generated: torch.Tensor) -> torch.Tensor:
        """generated: (B, t) ids so far -> logits for the next letter (B, V)."""

    @torch.no_grad()
    def generate(self, model: TinyVLM, images: torch.Tensor) -> torch.Tensor:
        """-> (B, <= max_len) ids; every finished row ends with <eos>."""
        with eval_mode(model):
            B = images.shape[0]
            out = torch.full((B, self.max_len), model.eos_id, dtype=torch.long, device=images.device)
            finished = torch.zeros(B, dtype=torch.bool, device=images.device)

            logits, state = self.prefill(model, images)
            t = 0
            for t in range(self.max_len):
                next_id = logits.argmax(dim=-1).masked_fill(finished, model.eos_id)
                out[:, t] = next_id
                finished |= next_id == model.eos_id
                if finished.all():          # genuine data-dependent stop
                    break
                logits = self.step(model, state, out[:, :t + 1])
            return out[:, :t + 1]

    __call__ = generate


@GENERATORS.register("naive")
class NaiveGreedyGenerator(Generator):
    def prefill(self, model, images):
        visual = model.encode_images(images)
        return model.decode(visual, model.context(0))[:, -1], visual

    def step(self, model, visual, generated):
        x = torch.cat([visual, model.embed_text(generated)], dim=1)
        return model.decode(x, model.context(0))[:, -1]


@dataclass
class _CachedState:
    cache: KVCache
    position: int          # sequence slot the next fed token occupies


@GENERATORS.register("cached")
class CachedGreedyGenerator(Generator):
    def prefill(self, model, images):
        visual = model.encode_images(images)
        cache = model.new_kv_cache(images.shape[0])
        logits = model.decode(visual, model.context(0, cache))[:, -1]
        return logits, _CachedState(cache, position=model.n_visual)

    def step(self, model, state: _CachedState, generated):
        x = model.embed_text(generated[:, -1:])                       # only the newest token
        logits = model.decode(x, model.context(state.position, state.cache))[:, -1]
        state.position += 1
        return logits
