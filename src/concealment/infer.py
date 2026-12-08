from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from src.concealment.model import SpatioTemporalUNet


class DLConcealer:
    """Eğitilmiş SpatioTemporalUNet ile BGR karelerde kayıp blok onarımı."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cuda",
        use_fp16: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.use_amp = use_fp16 and self.device.type == "cuda"

        ckpt = torch.load(str(weights_path), map_location=self.device, weights_only=True)
        base_ch = int(ckpt.get("base_ch", 24))
        self.model = SpatioTemporalUNet(base_ch=base_ch).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.inference_mode()
    def conceal(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray | None,
        loss_mask: np.ndarray,
    ) -> np.ndarray:
        """
        corrupted_bgr : (H, W, 3) uint8
        prev_bgr      : (H, W, 3) uint8 veya ilk karede None
        loss_mask     : (H, W) uint8/float (0 = sağlam, >0 = kayıp)
        """
        mask_f = (loss_mask > 0).astype(np.float32)
        if mask_f.sum() == 0:
            return corrupted_bgr

        if prev_bgr is None or prev_bgr.shape != corrupted_bgr.shape:
            prev_bgr = corrupted_bgr

        curr_rgb = cv2.cvtColor(corrupted_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        prev_rgb = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        curr_t = torch.from_numpy(curr_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        prev_t = torch.from_numpy(prev_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask_f).unsqueeze(0).unsqueeze(0).to(self.device)

        inp = torch.cat([curr_t, prev_t, mask_t], dim=1)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            out = self.model(inp)

        out_rgb = (out.squeeze(0).permute(1, 2, 0).float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)