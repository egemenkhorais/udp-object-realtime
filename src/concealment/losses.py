from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return kernel_2d.repeat(channels, 1, 1, 1)


def ssim_value(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    c1: float = 0.01 ** 2,
    c2: float = 0.03 ** 2,
) -> torch.Tensor:
    pred = pred.float()
    target = target.float()
    channels = pred.shape[1]
    window = _gaussian_window(window_size, 1.5, channels).to(device=pred.device, dtype=torch.float32)
    pad = window_size // 2

    mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = (F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq).clamp(min=0.0)
    sigma2_sq = (F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq).clamp(min=0.0)
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    den = ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)).clamp(min=1e-6)
    return (num / den).mean()


class MaskedConcealmentLoss(nn.Module):
    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 0.2) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred_f = pred.float()
            target_f = target.float()
            mask_f = mask.float()
            abs_err = torch.abs(pred_f - target_f)
            mask_3 = mask_f.expand_as(abs_err)
            masked_l1 = (abs_err * mask_3).sum() / (mask_3.sum() + 1e-6)
            ssim_loss = 1.0 - ssim_value(pred_f, target_f)
            return self.l1_weight * masked_l1 + self.ssim_weight * ssim_loss