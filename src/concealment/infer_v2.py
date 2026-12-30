from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.concealment.gmc import GlobalMotionCompensator
from src.concealment.model_v2 import GatedNAFConcealer


class DLConcealerV2:
    """
    Stateful AeroStream-Vision v2 concealer:
      - Tracks `prev1`, `prev2`, `prev_mask`, and `stale_age` across frames.
      - Computes a single 8-DoF Homography H per frame (returned for tracker reuse!).
      - Supports residual upsampling (`infer_scale < 1.0`) and optional zero-copy
        GPU RGB tensor output (`return_tensor=True`) for direct detector handoff.
    """

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cuda",
        use_fp16: bool = True,
        infer_scale: float = 0.5,
        gmc_scale: float = 0.30,
        use_homography: bool = True,
        max_stale_frames: float = 5.0,
    ) -> None:
        self.device = torch.device(device)
        self.use_amp = use_fp16 and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        self.infer_scale = float(infer_scale)
        self.max_stale_frames = max(1.0, float(max_stale_frames))

        self.gmc = GlobalMotionCompensator(scale=gmc_scale, use_homography=use_homography)

        ckpt = torch.load(str(weights_path), map_location=self.device, weights_only=True)
        base_ch = int(ckpt.get("base_ch", 32))
        self.model = GatedNAFConcealer(base_ch=base_ch).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self._prev1_bgr: np.ndarray | None = None
        self._prev2_bgr: np.ndarray | None = None
        self._prev_mask: np.ndarray | None = None
        self._prev_H: np.ndarray | None = None
        self._stale_age: np.ndarray | None = None

    def reset(self) -> None:
        self._prev1_bgr = None
        self._prev2_bgr = None
        self._prev_mask = None
        self._prev_H = None
        self._stale_age = None

    @torch.inference_mode()
    def step(
        self,
        corrupted_bgr: np.ndarray,
        loss_mask: np.ndarray,
        return_tensor: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, torch.Tensor | None]:
        """
        Repairs `corrupted_bgr` given `loss_mask` (255/1 = missing).
        Returns: (repaired_bgr, H_3x3_or_None, optional_gpu_rgb_bchw_01_tensor).
        """
        h, w = corrupted_bgr.shape[:2]
        mask_u8 = (loss_mask > 0).astype(np.uint8)
        has_loss = bool(np.any(mask_u8))

        H: np.ndarray | None = None
        if self._prev1_bgr is not None and self._prev1_bgr.shape[:2] == (h, w):
            H = self.gmc.estimate_homography(
                corrupted_bgr,
                self._prev1_bgr,
                mask_u8,
                prev_mask=self._prev_mask,
            )

        if not has_loss:
            out_bgr = corrupted_bgr
            out_tensor = None
            if return_tensor:
                u8 = torch.from_numpy(np.ascontiguousarray(out_bgr)).to(self.device, non_blocking=True)
                out_tensor = u8.flip(-1).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
            self._prev2_bgr = self._prev1_bgr
            self._prev1_bgr = out_bgr
            self._prev_mask = np.zeros((h, w), dtype=np.uint8)
            self._prev_H = H
            self._stale_age = np.zeros((h, w), dtype=np.float32)
            return out_bgr, H, out_tensor

        if self._prev1_bgr is None or self._prev1_bgr.shape[:2] != (h, w):
            prev1_w = corrupted_bgr
            prev2_w = corrupted_bgr
            stale_w = np.zeros((h, w), dtype=np.float32)
        else:
            prev1_w = self.gmc.warp_with_matrix(self._prev1_bgr, H)
            if self._prev2_bgr is not None and self._prev2_bgr.shape[:2] == (h, w):
                if H is not None and self._prev_H is not None:
                    H2 = (H @ self._prev_H).astype(np.float32)
                else:
                    H2 = H
                prev2_w = self.gmc.warp_with_matrix(self._prev2_bgr, H2)
            else:
                prev2_w = prev1_w
            if self._stale_age is not None and self._stale_age.shape[:2] == (h, w):
                stale_w = self.gmc.warp_with_matrix(
                    self._stale_age, H, interpolation=cv2.INTER_NEAREST
                )
            else:
                stale_w = np.zeros((h, w), dtype=np.float32)

        curr_u8 = torch.from_numpy(np.ascontiguousarray(corrupted_bgr)).to(self.device, non_blocking=True)
        p1_u8 = torch.from_numpy(np.ascontiguousarray(prev1_w)).to(self.device, non_blocking=True)
        p2_u8 = torch.from_numpy(np.ascontiguousarray(prev2_w)).to(self.device, non_blocking=True)
        m_u8 = torch.from_numpy(np.ascontiguousarray(mask_u8)).to(self.device, non_blocking=True)
        s_f32 = torch.from_numpy(np.ascontiguousarray(stale_w)).to(self.device, non_blocking=True)

        curr_t = curr_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        p1_t = p1_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        p2_t = p2_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        m_t = m_u8.unsqueeze(0).unsqueeze(0).float()
        s_t = (s_f32.unsqueeze(0).unsqueeze(0) / self.max_stale_frames).clamp_(0.0, 1.0)

        if self.infer_scale < 1.0:
            sh = max(32, int(round(h * self.infer_scale)))
            sw = max(32, int(round(w * self.infer_scale)))
            c_in = F.interpolate(curr_t, size=(sh, sw), mode="bilinear", align_corners=False)
            p1_in = F.interpolate(p1_t, size=(sh, sw), mode="bilinear", align_corners=False)
            p2_in = F.interpolate(p2_t, size=(sh, sw), mode="bilinear", align_corners=False)
            m_in = F.interpolate(m_t, size=(sh, sw), mode="nearest")
            s_in = F.interpolate(s_t, size=(sh, sw), mode="nearest")
        else:
            c_in, p1_in, p2_in, m_in, s_in = curr_t, p1_t, p2_t, m_t, s_t

        inp = torch.cat([c_in, p1_in, p2_in, m_in, s_in], dim=1)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            pred_in = self.model(inp)

        if self.infer_scale < 1.0:
            delta_in = pred_in.float() - p1_in
            delta_full = F.interpolate(delta_in, size=(h, w), mode="bilinear", align_corners=False)
            repaired_full = (p1_t + delta_full).clamp_(0.0, 1.0)
            out_t = curr_t * (1.0 - m_t) + repaired_full * m_t
        else:
            out_t = pred_in.float()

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

        # Update stale_age: intact pixels reset to 0, missing pixels age +1
        new_stale = np.zeros((h, w), dtype=np.float32)
        new_stale[mask_u8 > 0] = np.minimum(self.max_stale_frames, stale_w[mask_u8 > 0] + 1.0)

        self._prev2_bgr = self._prev1_bgr
        self._prev1_bgr = out_bgr
        self._prev_mask = mask_u8
        self._prev_H = H
        self._stale_age = new_stale

        return out_bgr, H, (out_t if return_tensor else None)
