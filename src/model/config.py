"""VLMConfig: everything that defines the network's architecture."""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class VLMConfig:
    image_size: int = 64
    in_channels: int = 3
    # stem + 3 stride-2 stages -> H'=W'=8 (matches the worked shape contract)
    encoder_channels: Tuple[int, ...] = (32, 64, 128, 128)

    # Variant selection -- each is a key into a Registry (see builders.py).
    visual_tokenizer: str = "cnn"            # "cnn" | "blind" (no-image baseline)
    positional_encoding: str = "axial_rope"  # "axial_rope" | "none"
    attention_mask: str = "prefix_lm"        # "prefix_lm" | "causal"

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 512   # 2x d_model, not the usual 4x -- keeps depth (4 layers)
                       # under the 1-3M param budget instead of cutting layers.
    dropout: float = 0.0
    rope_base: float = 10000.0

    vocab_size: int = 27   # 26 letters + <eos>
    eos_id: int = 26
    max_text_len: int = 45  # longest word the generator can produce (incl. <eos> step);
                            # sizes the precomputed RoPE/mask tables and the KV cache

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def visual_grid(self) -> tuple[int, int]:
        """(H', W') after the CNN's stride-2 stages. Shared by every
        VisualTokenizer so a blind model has exactly the same token count."""
        n_stages = len(self.encoder_channels) - 1
        assert self.image_size % (2 ** n_stages) == 0, \
            "image_size must be divisible by the total downsample factor"
        side = self.image_size // (2 ** n_stages)
        return side, side
