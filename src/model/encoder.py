"""
CNN encoder (image -> feature map) and adapter (feature map -> visual
tokens). No pretrained backbones, no attention here -- pure conv stack,
as required.
"""
import torch.nn as nn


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

    Downsample factor = 2 ** (len(channels) - 1).
    Default channels=(32,64,128,128), image_size=64 -> out_grid=(8,8),
    out_channels=128 -- matches the worked shape contract (64 visual
    tokens, C=128).
    """
    def __init__(self, in_channels, channels, image_size):
        super().__init__()
        assert len(channels) >= 2, "need at least a stem + one stride-2 stage"

        layers = [ConvBNAct(in_channels, channels[0], stride=1)]  # stem
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            layers.append(ConvBNAct(c_in, c_out, stride=2))
        self.net = nn.Sequential(*layers)

        n_stages = len(channels) - 1
        assert image_size % (2 ** n_stages) == 0, \
            "image_size must be divisible by the total downsample factor"
        out_size = image_size // (2 ** n_stages)
        self.out_grid = (out_size, out_size)      # (H', W')
        self.out_channels = channels[-1]

    def forward(self, x):
        # x: (B, in_channels, image_size, image_size)
        return self.net(x)  # (B, out_channels, H', W')


class Adapter(nn.Module):
    """
    Flatten spatial dims + linear projection to d_model.
    Raster order (row-major, W varies fastest along the flattened axis) --
    this MUST match rope.build_visual_positions's ordering, or RoPE
    rotates each token by the wrong (row, col).
    """
    def __init__(self, in_channels, d_model):
        super().__init__()
        self.proj = nn.Linear(in_channels, d_model)

    def forward(self, feat):
        # feat: (B, C, H, W) -> (B, H*W, d_model)
        B, C, H, W = feat.shape
        x = feat.flatten(2).transpose(1, 2)   # (B, H*W, C), raster order
        return self.proj(x)                   # (B, H*W, d_model)