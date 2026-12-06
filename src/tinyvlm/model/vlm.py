"""
TinyVLM: images -> VisualTokenizer -> visual tokens ++ text tokens
-> Transformer decoder -> LM head -> vocab logits.

The model exposes building blocks (encode_images / embed_text / decode)
rather than owning a decoding algorithm: decoding strategies live in
src/inference/generators.py and compose these blocks.
"""

import torch
import torch.nn as nn

from .attention import AttentionContext
from .decoder import TransformerDecoder
from .encoder import VisualTokenizer
from .kv_cache import NULL_CACHE, KVCache, StaticKVCache
from .masks import AttentionMask
from .rope import PositionalEncoding


class TinyVLM(nn.Module):
    def __init__(
        self,
        visual: VisualTokenizer,
        decoder: TransformerDecoder,
        positions: PositionalEncoding,
        mask: AttentionMask,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        eos_id: int = 26,
        max_text_len: int = 45,
    ):
        super().__init__()
        self.visual = visual
        self.decoder = decoder
        self.positions = positions
        self.mask = mask
        self.text_embed = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        self.eos_id = eos_id
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_visual = visual.n_visual
        self.max_text_len = max_text_len
        self.max_seq_len = self.n_visual + max_text_len

    # ---- building blocks -------------------------------------------------
    def encode_images(self, images):
        return self.visual(images)  # (B, n_visual, d)

    def embed_text(self, ids):
        return self.text_embed(ids)  # (B, n_text, d)

    def context(self, start: int, cache: KVCache = NULL_CACHE) -> AttentionContext:
        return AttentionContext(start, self.positions, self.mask, cache)

    def decode(self, x, ctx: AttentionContext):
        return self.lm_head(self.decoder(x, ctx))  # (B, T, vocab)

    def new_kv_cache(self, batch: int) -> StaticKVCache:
        p = self.lm_head.weight
        return StaticKVCache(
            len(self.decoder.blocks), batch, self.n_heads, self.max_seq_len, self.d_head, device=p.device, dtype=p.dtype
        )

    # ---- training forward -------------------------------------------------
    def forward(self, images, text_ids):
        """Teacher forcing. text_ids: (B, n_text) letters only (no <eos> fed in).
        Returns (B, n_visual + n_text, vocab); caller slices [n_visual-1:]."""
        assert text_ids.shape[1] <= self.max_text_len, (
            f"text length {text_ids.shape[1]} exceeds max_text_len={self.max_text_len} "
            "(the RoPE/mask tables are sized from it)"
        )
        x = torch.cat([self.encode_images(images), self.embed_text(text_ids)], dim=1)
        return self.decode(x, self.context(start=0))
