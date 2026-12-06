"""
Composition root for the model: config strings -> registry lookups ->
modules. This is the only place that decides WHICH variants are used.
"""

from .config import VLMConfig
from .decoder import TransformerDecoder
from .encoder import VISUAL_TOKENIZERS, VisualTokenizer
from .masks import ATTENTION_MASKS
from .rope import POSITIONAL_ENCODINGS
from .vlm import TinyVLM

__all__ = ["VLMConfig", "build_model", "build_visual_tokenizer"]


def build_visual_tokenizer(cfg: VLMConfig) -> VisualTokenizer:
    return VISUAL_TOKENIZERS.build(cfg.visual_tokenizer, cfg)


def build_decoder(cfg: VLMConfig) -> TransformerDecoder:
    return TransformerDecoder(cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)


def build_model(cfg: VLMConfig) -> TinyVLM:
    visual = build_visual_tokenizer(cfg)
    return TinyVLM(
        visual=visual,
        decoder=build_decoder(cfg),
        positions=POSITIONAL_ENCODINGS.build(cfg.positional_encoding, cfg, visual.grid),
        mask=ATTENTION_MASKS.build(cfg.attention_mask, cfg, visual.n_visual),
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        eos_id=cfg.eos_id,
        max_text_len=cfg.max_text_len,
    )
