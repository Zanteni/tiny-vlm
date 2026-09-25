"""
Config -> builders -> modules. Mirrors the AttentionConfig/build_attention
pattern already working in the ELT repo. One function per module, no
factory framework, no registry.
"""
from dataclasses import dataclass, field
from typing import Tuple

from .encoder import CNNEncoder, Adapter
from .decoder import TransformerDecoder
from .vlm import TinyVLM


@dataclass
class VLMConfig:
    image_size: int = 64
    in_channels: int = 3
    # stem + 3 stride-2 stages -> H'=W'=8 (matches the worked shape contract)
    encoder_channels: Tuple[int, ...] = (32, 64, 128, 128)

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 512   # 2x d_model, not the usual 4x -- keeps depth (4 layers)
                       # under the 1-3M param budget instead of cutting layers.
                       # See chat: total = 2,392,891 params at these defaults.
    dropout: float = 0.0
    rope_base: float = 10000.0

    vocab_size: int = 27   # 26 letters + <eos>
    eos_id: int = 26


def build_encoder(cfg: VLMConfig) -> CNNEncoder:
    return CNNEncoder(
        in_channels=cfg.in_channels,
        channels=list(cfg.encoder_channels),
        image_size=cfg.image_size,
    )


def build_adapter(cfg: VLMConfig) -> Adapter:
    return Adapter(in_channels=cfg.encoder_channels[-1], d_model=cfg.d_model)


def build_decoder(cfg: VLMConfig) -> TransformerDecoder:
    return TransformerDecoder(
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        rope_base=cfg.rope_base,
    )


def build_model(cfg: VLMConfig) -> TinyVLM:
    return TinyVLM(
        encoder=build_encoder(cfg),
        adapter=build_adapter(cfg),
        decoder=build_decoder(cfg),
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        eos_id=cfg.eos_id,
    )