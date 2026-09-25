"""
Decoder block: pre-norm attention + residual, pre-norm MLP + residual,
stacked n_layers times. Pre-norm (LayerNorm before the sublayer, not
after) trains more stably at small scale without needing the learning-
rate-warmup tuning post-norm typically wants.
"""
import torch.nn as nn

from .attention import MultiHeadAttention


class MLP(nn.Module):
    """The decoder's feed-forward sublayer: d_model -> d_ff -> d_model."""
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class DecoderBlock(nn.Module):
    """x = x + Attn(LN(x));  x = x + MLP(LN(x))."""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0, rope_base=10000.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, rope_base=rope_base, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout=dropout)

    def forward(self, x, mask, row_idx, col_idx):
        x = x + self.attn(self.ln1(x), mask, row_idx, col_idx)
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerDecoder(nn.Module):
    """Stack of DecoderBlocks + a final LayerNorm before the LM head."""
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.0, rope_base=10000.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout=dropout, rope_base=rope_base)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, x, mask, row_idx, col_idx):
        # x: (B, T, d_model); mask/row_idx/col_idx shared across all layers
        # (same sequence, same positions, every layer)
        for block in self.blocks:
            x = block(x, mask, row_idx, col_idx)
        return self.ln_f(x)