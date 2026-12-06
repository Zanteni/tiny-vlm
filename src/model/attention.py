"""
Handwritten multi-head self-attention.

No nn.MultiheadAttention / nn.Transformer* / F.scaled_dot_product_attention
here (SDPA is only used in tests/test_attention.py as ground truth).

What varies -- positions, mask, cache -- arrives in an AttentionContext of
strategy objects, so this one implementation serves training, uncached and
KV-cached decoding with no branches.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .kv_cache import KVCache
from .masks import AttentionMask, build_prefix_lm_mask  # noqa: F401 (re-export)
from .rope import PositionalEncoding


@dataclass(frozen=True)
class AttentionContext:
    start: int                     # sequence slot of x[:, 0]
    positions: PositionalEncoding
    mask: AttentionMask
    cache: KVCache


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, layer_idx=0, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.layer_idx = layer_idx
        self.scale = 1.0 / math.sqrt(self.d_head)

        # fused Q,K,V: one (d, 3d) GEMM; same #params as three bias-free (d, d)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def project_qkv(self, x):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        return qkv.permute(2, 0, 3, 1, 4).unbind(0)          # 3 x (B, H, T, Dh)

    def attend(self, q, k, v, mask: AttentionMask, start: int):
        """The attention op itself: softmax(q k^T / sqrt(d) + mask) v."""
        scores = (q * self.scale) @ k.transpose(-2, -1)       # (B, H, Tq, Tk)
        scores = mask.apply(scores, start)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        return attn @ v                                       # (B, H, Tq, Dh)

    def forward(self, x, ctx: AttentionContext):
        B, T, D = x.shape
        q, k, v = self.project_qkv(x)
        q, k = ctx.positions.rotate(q, k, ctx.start)
        k, v = ctx.cache.update(self.layer_idx, k, v, ctx.start)
        out = self.attend(q, k, v, ctx.mask, ctx.start)
        return self.w_o(out.transpose(1, 2).reshape(B, T, D))
