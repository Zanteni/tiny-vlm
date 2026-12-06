"""
Decoder: pre-norm attention + residual, pre-norm MLP + residual, stacked
n_layers times, then a final LayerNorm. Pre-norm trains more stably at
small scale than post-norm.
"""
import torch.nn as nn

from .attention import AttentionContext, MultiHeadAttention


class MLP(nn.Module):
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
    def __init__(self, d_model, n_heads, d_ff, layer_idx, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, layer_idx=layer_idx, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout=dropout)

    def forward(self, x, ctx: AttentionContext):
        x = x + self.attn(self.ln1(x), ctx)
        return x + self.mlp(self.ln2(x))


class TransformerDecoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, layer_idx=i, dropout=dropout)
            for i in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, x, ctx: AttentionContext):
        for block in self.blocks:
            x = block(x, ctx)
        return self.ln_f(x)
