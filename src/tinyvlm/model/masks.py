"""
Attention masks as strategies over a precomputed (T_max, T_max) table.

`apply(scores, start)` slices rows [start, start+q) and columns [0, k):
  - training forward : start=0, q=k=T          -> the full T x T block
  - cached prefill   : start=0, q=k=n_visual
  - cached step      : start=s, q=1, k=s+1     -> one row of the table
So one implementation is correct for every decoding mode, and a new mask
(sliding window, ...) automatically works with the KV cache too.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ..registry import Registry
from .config import VLMConfig

ATTENTION_MASKS: Registry[type["AttentionMask"]] = Registry("attention mask")


def build_prefix_lm_mask(n_visual, n_text, device=None):
    """True = allowed. visual<->visual bidirectional, text->visual always,
    text->text causal, visual->text never."""
    T = n_visual + n_text
    mask = torch.zeros(T, T, dtype=torch.bool, device=device)
    mask[:n_visual, :n_visual] = True
    mask[n_visual:, :n_visual] = True
    mask[n_visual:, n_visual:] = torch.tril(torch.ones(n_text, n_text, dtype=torch.bool, device=device))
    return mask


def build_causal_mask(n_visual, n_text, device=None):
    T = n_visual + n_text
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))


class AttentionMask(nn.Module, ABC):
    @abstractmethod
    def apply(self, scores: torch.Tensor, start: int) -> torch.Tensor:
        """scores: (B, H, q, k) with queries at slots [start, start+q)."""


class _TableMask(AttentionMask):
    """Shared slicing logic; subclasses only say which table to build."""

    builder = None  # staticmethod in subclasses

    def __init__(self, cfg: VLMConfig, n_visual: int):
        super().__init__()
        allowed = type(self).builder(n_visual, cfg.max_text_len)
        self.register_buffer("blocked", ~allowed, persistent=False)

    def apply(self, scores, start):
        q, k = scores.shape[-2:]
        return scores.masked_fill(self.blocked[start : start + q, :k], float("-inf"))


@ATTENTION_MASKS.register("prefix_lm")
class PrefixLMMask(_TableMask):
    builder = staticmethod(build_prefix_lm_mask)


@ATTENTION_MASKS.register("causal")
class CausalMask(_TableMask):
    """Ablation: visual tokens also attend causally (raster order)."""

    builder = staticmethod(build_causal_mask)
