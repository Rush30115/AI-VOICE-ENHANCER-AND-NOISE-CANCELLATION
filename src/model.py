"""Lightweight STFT Magnitude-Mask U-Net for real-time speech enhancement."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    """Two-layer 2D convolution block with BatchNorm and LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpeechUNet(nn.Module):
    """Encoder-decoder U-Net predicting a [0, 1] time-frequency magnitude mask.

    Input shape:  (B, 1, F, T) log1p-compressed STFT magnitude.
    Output shape: (B, 1, F, T) soft mask in [0, 1].
    """

    def __init__(self, base_channels: int = 24) -> None:
        super().__init__()
        c1, c2, c3, c4 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )

        self.enc1 = _ConvBlock(1, c1)
        self.enc2 = _ConvBlock(c1, c2)
        self.enc3 = _ConvBlock(c2, c3)
        self.bottleneck = _ConvBlock(c3, c4)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = _ConvBlock(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(c1 * 2, c1)

        self.head = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, freq_bins, time_frames = x.shape
        # Pad frequency & time dims to multiples of 8 for 3 pooling stages.
        pad_f = (8 - freq_bins % 8) % 8
        pad_t = (8 - time_frames % 8) % 8
        if pad_f or pad_t:
            x = F.pad(x, (0, pad_t, 0, pad_f), mode="reflect" if time_frames > 1 else "constant")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        mask = self.head(d1)
        return mask[:, :, :freq_bins, :time_frames]
