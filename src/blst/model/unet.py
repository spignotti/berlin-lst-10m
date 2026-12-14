"""Residual U-Net: coarse input plus a learned deviation, last layer initialised at zero."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _Block(nn.Module):
    """Two padded 3 x 3 convolutions, each with batch norm and ReLU."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class UNet(nn.Module):
    """Plain U-Net (old model/unet.py): stem, encoder, bottleneck, decoder, 1 x 1 head."""

    def __init__(self, in_channels: int, base: int, depth: int):
        super().__init__()
        widths = [base * 2**i for i in range(depth + 1)]
        self.depth = depth
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )
        self.encoders = nn.ModuleList(_Block(widths[i], widths[i + 1]) for i in range(depth))
        self.bottleneck = _Block(widths[depth], 2 * widths[depth])
        self.decoders = nn.ModuleList(
            _Block(3 * widths[i + 1], widths[i + 1]) for i in reversed(range(depth))
        )
        self.head = nn.Conv2d(widths[1], 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] % 2**self.depth or x.shape[-2] % 2**self.depth:
            raise ValueError(f"extent {tuple(x.shape[-2:])} not divisible by 2**{self.depth}")
        x = self.stem(x)
        skips = []
        for encoder in self.encoders:
            skip = encoder(x)
            skips.append(skip)
            x = F.max_pool2d(skip, 2)
        x = self.bottleneck(x)
        for decoder, skip in zip(self.decoders, reversed(skips), strict=True):
            x = decoder(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), skip], 1))
        return self.head(x)


class ResidualUNet(nn.Module):
    """LST at 10 m (K) = coarse input + U-Net deviation; the input is channels plus coarse."""

    def __init__(self, in_channels: int, base: int, depth: int, offset_k: float, scale_k: float):
        super().__init__()
        self.unet = UNet(in_channels + 1, base, depth)
        self.offset_k, self.scale_k = offset_k, scale_k
        nn.init.zeros_(self.unet.head.weight)
        nn.init.zeros_(self.unet.head.bias)

    def forward(self, x: Tensor, coarse: Tensor) -> Tensor:
        """x (B, C, H, W) scaled channels, coarse (B, H, W) in K -> (B, H, W) in K."""
        normed = torch.nan_to_num((coarse - self.offset_k) / self.scale_k, nan=0.0)
        delta = self.unet(torch.cat([x, normed.unsqueeze(1).to(x.dtype)], 1)).squeeze(1)
        return coarse + delta.float()
