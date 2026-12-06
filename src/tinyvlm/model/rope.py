"""
Positional encodings applied inside attention (to Q and K, never V).

AxialRoPE -- 2-D axial RoPE for the visual prefix, continuous 1-D RoPE for
text (Qwen2-VL M-RoPE pattern):
- head_dim is split into a "row" half and a "col" half.
- Visual token at grid (r, c) rotates its row-half by r, col-half by c.
- Text token t gets a scalar index p = max(H, W) + t on BOTH halves, so
  text-text relative rotation reduces to standard 1-D RoPE.

Optimisation vs the original: the (row, col) of every sequence slot is
fixed by its index, so cos/sin are precomputed ONCE for all T_max =
n_visual + max_text_len slots and stored as non-persistent buffers. A
forward just slices rows [start : start+T] -- the same code serves
training (start=0), prefill, and one-token cached decoding.

`apply_axial_rope` below is the original per-call implementation, kept as
the reference that tests/test_rope.py checks AxialRoPE against.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ..registry import Registry
from .config import VLMConfig

POSITIONAL_ENCODINGS: Registry[type["PositionalEncoding"]] = Registry("positional encoding")


# ---------------------------------------------------------------- positions
def build_visual_positions(H, W, device=None):
    """(row_idx, col_idx), each (H*W,), raster order."""
    rows = torch.arange(H, device=device).repeat_interleave(W)
    cols = torch.arange(W, device=device).repeat(H)
    return rows, cols


def build_text_positions(n_text, grid_extent, device=None):
    """(row_idx, col_idx), each (n_text,): shared scalar starting at grid_extent."""
    text_pos = torch.arange(grid_extent, grid_extent + n_text, device=device)
    return text_pos, text_pos


def build_axial_positions(H, W, n_text, device=None):
    v_row, v_col = build_visual_positions(H, W, device=device)
    t_row, t_col = build_text_positions(n_text, grid_extent=max(H, W), device=device)
    return torch.cat([v_row, t_row]), torch.cat([v_col, t_col])


def _rope_freqs(dim_half, base=10000.0, device=None):
    return 1.0 / (base ** (torch.arange(0, dim_half, 2, device=device).float() / dim_half))


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


# ---------------------------------------------------------- reference impl
def _apply_rope_1d(x, pos_idx, inv_freq):
    freqs = torch.outer(pos_idx.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return x * emb.cos()[None, None] + _rotate_half(x) * emb.sin()[None, None]


def apply_axial_rope(q, k, row_idx, col_idx, base=10000.0):
    """Reference (uncached) axial RoPE. q, k: (B, H, T, head_dim)."""
    head_dim = q.shape[-1]
    assert head_dim % 4 == 0, "head_dim must be divisible by 4 for axial RoPE"
    half = head_dim // 2
    inv_freq = _rope_freqs(half, base=base, device=q.device)

    def rotate(x):
        return torch.cat(
            [
                _apply_rope_1d(x[..., :half], row_idx, inv_freq),
                _apply_rope_1d(x[..., half:], col_idx, inv_freq),
            ],
            dim=-1,
        )

    return rotate(q), rotate(k)


# ------------------------------------------------------------- strategies
class PositionalEncoding(nn.Module, ABC):
    @abstractmethod
    def rotate(self, q: torch.Tensor, k: torch.Tensor, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: (B, H, T, d_head) occupying sequence slots [start, start+T)."""


@POSITIONAL_ENCODINGS.register("axial_rope")
class AxialRoPE(PositionalEncoding):
    def __init__(self, cfg: VLMConfig, grid: tuple[int, int]):
        super().__init__()
        assert cfg.d_head % 4 == 0, "head_dim must be divisible by 4 for axial RoPE"
        H, W = grid
        half = cfg.d_head // 2
        row, col = build_axial_positions(H, W, cfg.max_text_len)  # (T_max,)
        inv_freq = _rope_freqs(half, base=cfg.rope_base)

        def angles(pos):  # (T_max, half)
            f = torch.outer(pos.float(), inv_freq)
            return torch.cat([f, f], dim=-1)

        emb = torch.cat([angles(row), angles(col)], dim=-1)  # (T_max, d_head)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self.half = half

    def _rotate_pairs(self, x):
        # rotate-half applied independently within the row half and col half
        x_row, x_col = x.split(self.half, dim=-1)
        return torch.cat([_rotate_half(x_row), _rotate_half(x_col)], dim=-1)

    def rotate(self, q, k, start):
        T = q.shape[-2]
        cos, sin = self.cos[start : start + T], self.sin[start : start + T]  # (T, d_head)
        return (q * cos + self._rotate_pairs(q) * sin, k * cos + self._rotate_pairs(k) * sin)


@POSITIONAL_ENCODINGS.register("none")
class NoPositionalEncoding(PositionalEncoding):
    """Ablation: no position information at all (Null Object)."""

    def __init__(self, cfg: VLMConfig = None, grid=None):
        super().__init__()

    def rotate(self, q, k, start):
        return q, k
