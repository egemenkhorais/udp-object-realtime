from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.concealment.model import SpatioTemporalUNet


class DLConcealer:
    """Eğitilmiş SpatioTemporalUNet ile GPU-hızlandırılmış kayıp blok onarımı."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cuda",
        use_fp16: bool = True,
        infer_scale: float = 0.5,
    ) -> None:
        self.device = torch.device(device)
        self.use_amp = use_fp16 and self.device.type == "cuda"
        self.infer_scale = float(infer_scale)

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
        mask_bool = loss_mask > 0
        if not np.any(mask_bool):
            return corrupted_bgr

        if prev_bgr is None or prev_bgr.shape != corrupted_bgr.shape:
            prev_bgr = corrupted_bgr

        h, w = corrupted_bgr.shape[:2]

        # uint8 olarak GPU'ya kopyala (float32'ye göre 4x daha az veri aktarımı)
        curr_u8 = torch.from_numpy(np.ascontiguousarray(corrupted_bgr)).to(self.device, non_blocking=True)
        prev_u8 = torch.from_numpy(np.ascontiguousarray(prev_bgr)).to(self.device, non_blocking=True)
        mask_u8 = torch.from_numpy(np.ascontiguousarray(mask_bool)).to(self.device, non_blocking=True)

        # BGR -> RGB, [0, 1], (1, 3, H, W) dönüşümlerini GPU'da yap
        curr_t = curr_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        prev_t = prev_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        mask_t = mask_u8.unsqueeze(0).unsqueeze(0).float()

        if self.infer_scale < 1.0:
            sh = max(32, int(round(h * self.infer_scale)))
            sw = max(32, int(round(w * self.infer_scale)))
            curr_in = F.interpolate(curr_t, size=(sh, sw), mode="bilinear", align_corners=False)
            prev_in = F.interpolate(prev_t, size=(sh, sw), mode="bilinear", align_corners=False)
            mask_in = F.interpolate(mask_t, size=(sh, sw), mode="nearest")
        else:
            curr_in, prev_in, mask_in = curr_t, prev_t, mask_t

        inp = torch.cat([curr_in, prev_in, mask_in], dim=1)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            pred_in = self.model(inp)

        if self.infer_scale < 1.0:
            pred_full = F.interpolate(pred_in.float(), size=(h, w), mode="bilinear", align_corners=False)
            out_t = curr_t * (1.0 - mask_t) + pred_full * mask_t
        else:
            out_t = pred_in.float()

        # RGB -> BGR uint8 dönüşümünü GPU'da tamamlayıp tek seferde CPU'ya çek
        out_bgr = (
            out_t.squeeze(0)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .flip(-1)
            .contiguous()
            .cpu()
            .numpy()
        )
        return out_bgr