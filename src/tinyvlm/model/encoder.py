"""
Visual tokenizers: images -> (B, n_visual, d_model).

  cnn   : CNN encoder (feature map) + adapter (flatten + project). No
          pretrained backbones, no attention -- pure conv stack, as required.
  blind : the no-image baseline. Same token count and grid, but tokens are
          learned constants that never look at the pixels. Everything else
          in the model (decoder, positions, mask) stays identical, so the
          only variable changed in the comparison is "can it see the image".
"""

from abc import ABC, abstractmethod
from itertools import pairwise

import torch
import torch.nn as nn

from ..registry import Registry
from .config import VLMConfig

VISUAL_TOKENIZERS: Registry[type["VisualTokenizer"]] = Registry("visual tokenizer")


class ConvBNAct(nn.Module):
    """Conv3x3 -> BatchNorm -> ReLU. The single reusable building block."""

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CNNEncoder(nn.Module):
    """
    Stem (stride 1, full resolution) + (len(channels)-1) stride-2 stages.
    3x3 kernels throughout (never a single non-overlapping large-stride
    conv -- that would be a disguised ViT patch-embed, not a CNN).
    Default channels=(32,64,128,128), image_size=64 -> (B, 128, 8, 8).
    """

    def __init__(self, in_channels, channels, image_size):
        super().__init__()
        assert len(channels) >= 2, "need at least a stem + one stride-2 stage"
        layers = [ConvBNAct(in_channels, channels[0], stride=1)]
        layers += [ConvBNAct(c_in, c_out, stride=2) for c_in, c_out in pairwise(channels)]
        self.net = nn.Sequential(*layers)

        n_stages = len(channels) - 1
        assert image_size % (2**n_stages) == 0
        side = image_size // (2**n_stages)
        self.out_grid = (side, side)
        self.out_channels = channels[-1]

    def forward(self, x):
        return self.net(x)  # (B, out_channels, H', W')


class Adapter(nn.Module):
    """
    Flatten spatial dims + linear projection to d_model. Raster order
    (row-major, W fastest) -- MUST match rope.build_visual_positions, or
    RoPE rotates each token by the wrong (row, col).
    """

    def __init__(self, in_channels, d_model):
        super().__init__()
        self.proj = nn.Linear(in_channels, d_model)

    def forward(self, feat):
        x = feat.flatten(2).transpose(1, 2)  # (B, H*W, C), raster order
        return self.proj(x)  # (B, H*W, d_model)


class VisualTokenizer(nn.Module, ABC):
    """images (B, C, S, S) -> visual tokens (B, H*W, d_model)."""

    grid: tuple[int, int]

    @property
    def n_visual(self) -> int:
        return self.grid[0] * self.grid[1]

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor: ...


@VISUAL_TOKENIZERS.register("cnn")
class CNNVisualTokenizer(VisualTokenizer):
    def __init__(self, cfg: VLMConfig):
        super().__init__()
        self.encoder = CNNEncoder(cfg.in_channels, list(cfg.encoder_channels), cfg.image_size)
        self.adapter = Adapter(cfg.encoder_channels[-1], cfg.d_model)
        self.grid = self.encoder.out_grid

    def forward(self, images):
        return self.adapter(self.encoder(images))


@VISUAL_TOKENIZERS.register("blind")
class BlindVisualTokenizer(VisualTokenizer):
    """Learned constant tokens. The image contributes only its batch size."""

    def __init__(self, cfg: VLMConfig):
        super().__init__()
        self.grid = cfg.visual_grid
        self.tokens = nn.Parameter(torch.randn(self.n_visual, cfg.d_model) * 0.02)

    def forward(self, images):
        return self.tokens.unsqueeze(0).expand(images.shape[0], -1, -1)
