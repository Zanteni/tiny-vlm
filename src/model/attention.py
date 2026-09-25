"""
Handwritten multi-head self-attention with axial RoPE (2-D for the visual
prefix, continuous 1-D for text) and a prefix-LM mask: bidirectional over
visual tokens, causal over text, text sees all visual tokens.

No nn.MultiheadAttention / nn.Transformer* / F.scaled_dot_product_attention
used here. SDPA is only used in tests/test_attention.py as ground truth.
"""
import math
import torch
import torch.nn as nn

from .rope import apply_axial_rope


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, rope_base=10000.0, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.rope_base = rope_base

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, row_idx, col_idx):
        # x:    (B, T, d_model)
        # mask: (T, T) bool, True = allowed to attend
        # row_idx, col_idx: (T,) from rope.build_axial_positions
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head

        q = self.w_q(x).view(B, T, H, Dh).transpose(1, 2)  # (B,H,T,Dh)
        k = self.w_k(x).view(B, T, H, Dh).transpose(1, 2)
        v = self.w_v(x).view(B, T, H, Dh).transpose(1, 2)

        q, k = apply_axial_rope(q, k, row_idx, col_idx, base=self.rope_base)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)   # (B,H,T,T)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = attn @ v                                        # (B,H,T,Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)   # (B,T,D)
        return self.w_o(out)


def build_prefix_lm_mask(n_visual, n_text, device=None):
    """
    True = allowed to attend.
      rows/cols 0 .. n_visual-1               : visual tokens
      rows/cols n_visual .. n_visual+n_text-1 : text tokens
    """
    T = n_visual + n_text
    mask = torch.zeros(T, T, dtype=torch.bool, device=device)

    mask[:n_visual, :n_visual] = True                       # visual -> visual: bidirectional
    mask[n_visual:, :n_visual] = True                        # text -> visual: always allowed

    text_causal = torch.tril(torch.ones(n_text, n_text, dtype=torch.bool, device=device))
    mask[n_visual:, n_visual:] = text_causal                 # text -> text: causal

    # visual -> text stays False: visual tokens never see letters
    return mask