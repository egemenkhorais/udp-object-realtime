from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class GatedConv2d(nn.Module):
    """Mask-aware gated convolution to suppress block-boundary seam artifacts."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.feature_conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding)
        self.gate_conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding)
        self.norm = LayerNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = F.silu(self.norm(self.feature_conv(x)))
        gate = torch.sigmoid(self.gate_conv(x))
        return feat * gate


class NAFBlock(nn.Module):
    """
    Lightweight Nonlinear Activation-Free Block (Chen et al., ECCV 2022)
    with SimpleGate + Simplified Channel Attention — ideal for real-time restoration.
    """

    def __init__(self, channels: int, ffn_expand: int = 2) -> None:
        super().__init__()
        dw_ch = channels * 2
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        ffn_ch = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        x = x + y * self.beta

        z = self.norm2(x)
        z = self.conv4(z)
        z = self.sg(z)
        z = self.conv5(z)
        return x + z * self.gamma


class GatedNAFConcealer(nn.Module):
    """
    AeroStream-Vision v2: 11-channel Detection-Guided Spatio-Temporal Concealer.
    Input: (B, 11, H, W)
      [0:3]  corrupted_t
      [3:6]  warped_prev1 (t-1 aligned to t via 8-DoF Homography)
      [6:9]  warped_prev2 (t-2 aligned to t via composed Homography)
      [9:10] loss_mask_t  (1.0 = missing pixel, 0.0 = intact pixel)
      [10:11] stale_age_t (normalized age of prior concealed pixels in [0, 1])
    Output: (B, 3, H, W) in [0, 1], bit-exact on intact pixels.
    Head predicts:
      - delta (3 ch, tanh): residual correction on temporally blended reference
      - alpha (1 ch, sigmoid): adaptive blend weight between warped_prev1 and warped_prev2
    """

    IN_CHANNELS = 11

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        # Gated input stem handles hard zero/intact mask boundaries cleanly
        self.stem = nn.Sequential(
            GatedConv2d(self.IN_CHANNELS, c1, kernel_size=3, padding=1),
            NAFBlock(c1),
        )

        self.down1 = nn.Conv2d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = nn.Sequential(NAFBlock(c2), NAFBlock(c2))

        self.down2 = nn.Conv2d(c2, c3, kernel_size=2, stride=2)
        self.enc3 = nn.Sequential(NAFBlock(c3), NAFBlock(c3))

        self.down3 = nn.Conv2d(c3, c4, kernel_size=2, stride=2)
        self.bottleneck = nn.Sequential(NAFBlock(c4), NAFBlock(c4))

        self.up3 = nn.Conv2d(c4, c3, kernel_size=1)
        self.dec3 = nn.Sequential(nn.Conv2d(c3 * 2, c3, kernel_size=1), NAFBlock(c3))

        self.up2 = nn.Conv2d(c3, c2, kernel_size=1)
        self.dec2 = nn.Sequential(nn.Conv2d(c2 * 2, c2, kernel_size=1), NAFBlock(c2))

        self.up1 = nn.Conv2d(c2, c1, kernel_size=1)
        self.dec1 = nn.Sequential(nn.Conv2d(c1 * 2, c1, kernel_size=1), NAFBlock(c1))

        # 3 delta channels + 1 temporal blend logit
        self.head = nn.Conv2d(c1, 4, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.zero_()
            # Start near warped_prev1 (sigmoid(2.0) ≈ 0.88) for smooth convergence
            self.head.bias[3] = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        corrupted_t = x[:, 0:3]
        prev1 = x[:, 3:6]
        prev2 = x[:, 6:9]
        mask = x[:, 9:10]

        _, _, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h > 0 or pad_w > 0) else x

        e1 = self.stem(x_in)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))

        d3 = self.up3(F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out_raw = self.head(d1)
        if pad_h > 0 or pad_w > 0:
            out_raw = out_raw[:, :, :h, :w]

        delta = torch.tanh(out_raw[:, 0:3])
        alpha = torch.sigmoid(out_raw[:, 3:4])

        base_ref = alpha * prev1 + (1.0 - alpha) * prev2
        repaired_missing = torch.clamp(base_ref + delta, 0.0, 1.0)
        return corrupted_t * (1.0 - mask) + repaired_missing * mask
