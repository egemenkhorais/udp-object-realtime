from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Hafif çift 3x3 konvolüsyon bloğu (BatchNorm + SiLU)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatioTemporalUNet(nn.Module):
    """
    7-kanallı hafif Spatio-Temporal U-Net.
    Giriş:  (B, 7, H, W) -> [corrupted_t (3), prev_frame (3), loss_mask (1)]
    Çıkış:  (B, 3, H, W) -> [0, 1] aralığında onarılmış kare
    """

    def __init__(self, base_ch: int = 24) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        # Encoder (3 kademe downsample -> /8)
        self.enc1 = ConvBlock(7, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.bottleneck = ConvBlock(c3, c4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Decoder (bilinear upsample + skip connection)
        self.up3 = nn.Conv2d(c4, c3, kernel_size=1)
        self.dec3 = ConvBlock(c3 * 2, c3)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=1)
        self.dec2 = ConvBlock(c2 * 2, c2)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=1)
        self.dec1 = ConvBlock(c1 * 2, c1)

        # prev_frame üzerine eklenecek düzeltme (delta) başlığı
        self.head = nn.Conv2d(c1, 3, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        corrupted_t = x[:, 0:3]
        prev_t = x[:, 3:6]
        mask = x[:, 6:7]  # 1.0 = kayıp piksel, 0.0 = sağlam piksel

        _, _, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = x

        # Encoder
        e1 = self.enc1(x_in)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        # Decoder
        d3 = self.up3(F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        delta = torch.tanh(self.head(d1))
        if pad_h > 0 or pad_w > 0:
            delta = delta[:, :, :h, :w]

        repaired_missing = torch.clamp(prev_t + delta, 0.0, 1.0)
        return corrupted_t * (1.0 - mask) + repaired_missing * mask