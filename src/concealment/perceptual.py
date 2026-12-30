from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.concealment.losses import ssim_value


def _sobel_edges(img: torch.Tensor) -> torch.Tensor:
    gray = (0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]).float()
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device, dtype=torch.float32)
    ky = kx.t()
    kx = kx.view(1, 1, 3, 3)
    ky = ky.view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


class YOLOFeatureExtractor(nn.Module):
    """
    Frozen Ultralytics YOLO backbone feature extractor (P2/4, P3/8, P4/16)
    for detection-guided perceptual concealment loss.
    """

    def __init__(self, weights_path: str | Path, layer_indices: tuple[int, ...] = (2, 4, 6)) -> None:
        super().__init__()
        from ultralytics import YOLO

        yolo = YOLO(str(weights_path))
        net = yolo.model
        # Keep only backbone layers up to max requested index to save VRAM and compute
        max_idx = max(layer_indices)
        seq = getattr(net, "model", None)
        if seq is None or len(seq) <= max_idx:
            raise ValueError(f"Beklenmeyen YOLO model yapısı; katman indeksleri geçersiz: {layer_indices}")

        self.backbone_layers = nn.ModuleList(list(seq[: max_idx + 1]))
        self.layer_indices = set(layer_indices)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        # Always keep frozen teacher in eval mode
        return super().train(False)

    def forward(self, x_rgb_01: torch.Tensor) -> list[torch.Tensor]:
        # Ultralytics expects [0, 1] RGB (B, 3, H, W)
        x = x_rgb_01.float()
        # Pad to multiple of 32 for clean stride alignment
        _, _, h, w = x.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        feats: list[torch.Tensor] = []
        cur = x
        for idx, layer in enumerate(self.backbone_layers):
            cur = layer(cur)
            if idx in self.layer_indices:
                feats.append(cur)
        return feats


class DetectionGuidedConcealmentLoss(nn.Module):
    """
    Composite AeroStream v2 loss:
      L = l1_w * MaskedL1 + ssim_w * (1 - SSIM) + edge_w * MaskedSobelL1 + feat_w * MaskedYOLOFeatL1
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.20,
        edge_weight: float = 0.15,
        feat_weight: float = 0.25,
        yolo_weights: str | Path | None = None,
        layer_indices: tuple[int, ...] = (2, 4, 6),
    ) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.edge_weight = edge_weight
        self.feat_weight = feat_weight
        self.feature_extractor: YOLOFeatureExtractor | None = None
        if yolo_weights is not None and feat_weight > 0:
            self.feature_extractor = YOLOFeatureExtractor(yolo_weights, layer_indices=layer_indices)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred_f = pred.float()
            target_f = target.float()
            mask_f = mask.float()
            mask_3 = mask_f.expand_as(pred_f)

            masked_l1 = (torch.abs(pred_f - target_f) * mask_3).sum() / (mask_3.sum() + 1e-6)
            ssim_loss = 1.0 - ssim_value(pred_f, target_f)

            # Dilate mask slightly for edge continuity along tile seams
            mask_dil = F.max_pool2d(mask_f, kernel_size=5, stride=1, padding=2)
            edge_pred = _sobel_edges(pred_f)
            edge_tgt = _sobel_edges(target_f)
            edge_loss = (torch.abs(edge_pred - edge_tgt) * mask_dil).sum() / (mask_dil.sum() + 1e-6)

            feat_loss = torch.zeros((), device=pred_f.device, dtype=torch.float32)
            if self.feature_extractor is not None and self.feat_weight > 0:
                pred_feats = self.feature_extractor(pred_f)
                with torch.no_grad():
                    tgt_feats = self.feature_extractor(target_f)
                layer_losses = []
                for pf, tf in zip(pred_feats, tgt_feats):
                    m_feat = F.interpolate(mask_dil, size=pf.shape[2:], mode="bilinear", align_corners=False)
                    diff = torch.abs(pf - tf)
                    w_sum = m_feat.sum() * pf.shape[1] + 1e-6
                    layer_losses.append((diff * m_feat).sum() / w_sum)
                if layer_losses:
                    feat_loss = torch.stack(layer_losses).mean()

            total = (
                self.l1_weight * masked_l1
                + self.ssim_weight * ssim_loss
                + self.edge_weight * edge_loss
                + self.feat_weight * feat_loss
            )
            stats = {
                "l1": float(masked_l1.detach().item()),
                "ssim_loss": float(ssim_loss.detach().item()),
                "edge": float(edge_loss.detach().item()),
                "feat": float(feat_loss.detach().item()),
            }
            return total, stats
