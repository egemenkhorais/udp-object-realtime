from __future__ import annotations

import math

import cv2
import numpy as np


class GlobalMotionCompensator:
    """
    Kayıp blok maskesini dikkate alarak ardışık iki kare arasındaki
    küresel İHA kamera hareketini (2D Afin: öteleme + dönme + ölçek) telafi eder.
    """

    def __init__(
        self,
        scale: float = 0.22,
        max_corners: int = 80,
        quality_level: float = 0.02,
        min_distance: int = 8,
        min_inliers: int = 8,
    ) -> None:
        self.scale = scale
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.min_inliers = min_inliers
        self._erode_kernel = np.ones((3, 3), dtype=np.uint8)
        self._lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)

    @staticmethod
    def _to_mask_u8(loss_mask: np.ndarray) -> np.ndarray:
        if loss_mask.dtype == np.uint8:
            return loss_mask
        return (loss_mask > 0).astype(np.uint8)

    def estimate_affine(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray,
        loss_mask: np.ndarray,
    ) -> np.ndarray | None:
        h, w = corrupted_bgr.shape[:2]
        sw = max(64, int(round(w * self.scale)))
        sh = max(64, int(round(h * self.scale)))
        sx = sw / w
        sy = sh / h

        prev_gray = cv2.cvtColor(
            cv2.resize(prev_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2GRAY,
        )
        curr_gray = cv2.cvtColor(
            cv2.resize(corrupted_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2GRAY,
        )

        # Tam çözünürlüklü ara kopya üretmeden sadece küçük boyutta geçerli maskeyi çıkar
        mask_u8 = self._to_mask_u8(loss_mask)
        mask_small = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
        valid_safe = cv2.erode((mask_small == 0).astype(np.uint8), self._erode_kernel, iterations=1)

        pts_prev = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=3,
        )
        if pts_prev is None or len(pts_prev) < self.min_inliers:
            return None

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts_prev,
            None,
            winSize=(11, 11),
            maxLevel=2,
            criteria=self._lk_criteria,
        )
        if pts_curr is None or status is None:
            return None

        ok = status.ravel() == 1
        p0 = pts_prev[ok].reshape(-1, 2)
        p1 = pts_curr[ok].reshape(-1, 2)
        if len(p0) < self.min_inliers:
            return None

        xi = np.rint(p1[:, 0]).astype(np.int32)
        yi = np.rint(p1[:, 1]).astype(np.int32)
        in_bounds = (xi >= 0) & (xi < sw) & (yi >= 0) & (yi < sh)
        p0, p1, xi, yi = p0[in_bounds], p1[in_bounds], xi[in_bounds], yi[in_bounds]
        if len(p0) < self.min_inliers:
            return None

        in_valid = valid_safe[yi, xi] > 0
        p0, p1 = p0[in_valid], p1[in_valid]
        if len(p0) < self.min_inliers:
            return None

        M, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=150,
            confidence=0.98,
        )
        if M is None or inliers is None or int(inliers.sum()) < self.min_inliers:
            return None

        scale_est = math.hypot(float(M[0, 0]), float(M[1, 0]))
        if not (0.85 <= scale_est <= 1.15):
            return None

        M_full = np.array(
            [
                [M[0, 0], M[0, 1] * (sy / sx), M[0, 2] / sx],
                [M[1, 0] * (sx / sy), M[1, 1], M[1, 2] / sy],
            ],
            dtype=np.float32,
        )
        if math.hypot(float(M_full[0, 2]), float(M_full[1, 2])) > max(w, h) * 0.15:
            return None
        return M_full

    def warp_prev(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray | None,
        loss_mask: np.ndarray,
    ) -> np.ndarray:
        if prev_bgr is None or prev_bgr.shape != corrupted_bgr.shape:
            return corrupted_bgr
        M_full = self.estimate_affine(corrupted_bgr, prev_bgr, loss_mask)
        if M_full is None:
            return prev_bgr
        h, w = corrupted_bgr.shape[:2]
        return cv2.warpAffine(
            prev_bgr,
            M_full,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def conceal(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray | None,
        loss_mask: np.ndarray,
    ) -> np.ndarray:
        mask_u8 = self._to_mask_u8(loss_mask)
        if cv2.countNonZero(mask_u8) == 0:
            return corrupted_bgr
        warped = self.warp_prev(corrupted_bgr, prev_bgr, mask_u8)
        out = corrupted_bgr.copy()
        cv2.copyTo(warped, mask_u8, out)
        return out