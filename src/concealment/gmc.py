from __future__ import annotations

import math

import cv2
import numpy as np


class GlobalMotionCompensator:
    """
    Kayıp blok maskesini dikkate alarak ardışık iki kare arasındaki
    küresel İHA kamera hareketini telafi eder.
    - use_homography=True: 8-DoF Homography (pitch/tilt/perspektif dahil),
      başarısız olursa otomatik 4-DoF Affine yedeği.
    - prev_mask verilirse önceki karede onarılmış sentetik piksellerden
      köşe seçilmesi engellenir.
    """

    def __init__(
        self,
        scale: float = 0.25,
        max_corners: int = 100,
        quality_level: float = 0.015,
        min_distance: int = 8,
        min_inliers: int = 8,
        use_homography: bool = True,
    ) -> None:
        self.scale = scale
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.min_inliers = min_inliers
        self.use_homography = use_homography
        self._erode_kernel = np.ones((3, 3), dtype=np.uint8)
        self._lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)

    @staticmethod
    def _to_mask_u8(loss_mask: np.ndarray) -> np.ndarray:
        if loss_mask.dtype == np.uint8:
            return loss_mask
        return (loss_mask > 0).astype(np.uint8)

    def _match_points(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray,
        loss_mask: np.ndarray,
        prev_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int, int, float, float] | None:
        h, w = corrupted_bgr.shape[:2]
        sw = max(64, int(round(w * self.scale)))
        sh = max(64, int(round(h * self.scale)))
        sx = sw / float(w)
        sy = sh / float(h)

        prev_gray = cv2.cvtColor(
            cv2.resize(prev_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2GRAY,
        )
        curr_gray = cv2.cvtColor(
            cv2.resize(corrupted_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2GRAY,
        )

        # Maske-filtreli köşe seçimi: önceki karedeki onarılmış sentetik pikseller hariç tutulur
        feat_mask = None
        if prev_mask is not None and prev_mask.shape[:2] == (h, w):
            pm_u8 = self._to_mask_u8(prev_mask)
            pm_small = cv2.resize(pm_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
            feat_mask = cv2.erode((pm_small == 0).astype(np.uint8) * 255, self._erode_kernel, iterations=1)
            if cv2.countNonZero(feat_mask) < 64:
                feat_mask = None

        mask_u8 = self._to_mask_u8(loss_mask)
        mask_small = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
        valid_safe = cv2.erode((mask_small == 0).astype(np.uint8), self._erode_kernel, iterations=1)

        pts_prev = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=feat_mask,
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

        return p0, p1, w, h, sx, sy

    def _estimate_affine_from_pts(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        w: int,
        h: int,
        sx: float,
        sy: float,
    ) -> np.ndarray | None:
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

    def estimate_affine(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray,
        loss_mask: np.ndarray,
        prev_mask: np.ndarray | None = None,
    ) -> np.ndarray | None:
        matched = self._match_points(corrupted_bgr, prev_bgr, loss_mask, prev_mask=prev_mask)
        if matched is None:
            return None
        return self._estimate_affine_from_pts(*matched)

    def estimate_homography(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray,
        loss_mask: np.ndarray,
        prev_mask: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """
        8-DoF Homography (3x3 float32) tahmin eder; perspektif/ölçek/öteleme
        güvenlik kontrollerini geçemezse 4-DoF Affine matrisini 3x3'e yükselterek döner.
        """
        matched = self._match_points(corrupted_bgr, prev_bgr, loss_mask, prev_mask=prev_mask)
        if matched is None:
            return None
        p0, p1, w, h, sx, sy = matched

        if self.use_homography and len(p0) >= max(self.min_inliers, 10):
            H_small, inliers = cv2.findHomography(
                p0,
                p1,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.5,
                maxIters=200,
                confidence=0.99,
            )
            if H_small is not None and inliers is not None and int(inliers.sum()) >= self.min_inliers:
                # Normalize and lift to full resolution: H_full = S^{-1} @ H_small @ S
                if abs(H_small[2, 2]) > 1e-8:
                    H_small = H_small / H_small[2, 2]
                    S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    S_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    H_full = S_inv @ H_small @ S
                    if abs(H_full[2, 2]) > 1e-8:
                        H_full /= H_full[2, 2]
                        det2 = float(H_full[0, 0] * H_full[1, 1] - H_full[0, 1] * H_full[1, 0])
                        persp_ok = (abs(H_full[2, 0]) < 2e-3) and (abs(H_full[2, 1]) < 2e-3)
                        det_ok = 0.70 <= det2 <= 1.40
                        # Check image center displacement
                        cx, cy = w * 0.5, h * 0.5
                        denom = H_full[2, 0] * cx + H_full[2, 1] * cy + 1.0
                        if persp_ok and det_ok and abs(denom) > 0.2:
                            tx = (H_full[0, 0] * cx + H_full[0, 1] * cy + H_full[0, 2]) / denom - cx
                            ty = (H_full[1, 0] * cx + H_full[1, 1] * cy + H_full[1, 2]) / denom - cy
                            if math.hypot(tx, ty) <= max(w, h) * 0.15:
                                return H_full.astype(np.float32)

        # Graceful fallback to 4-DoF Affine lifted to 3x3
        M = self._estimate_affine_from_pts(p0, p1, w, h, sx, sy)
        if M is None:
            return None
        H_aff = np.eye(3, dtype=np.float32)
        H_aff[:2, :] = M
        return H_aff

    @staticmethod
    def warp_with_matrix(
        frame: np.ndarray,
        matrix: np.ndarray | None,
        interpolation: int = cv2.INTER_LINEAR,
        border_mode: int = cv2.BORDER_REPLICATE,
    ) -> np.ndarray:
        if matrix is None:
            return frame
        h, w = frame.shape[:2]
        if matrix.shape == (3, 3):
            return cv2.warpPerspective(
                frame,
                matrix.astype(np.float32),
                (w, h),
                flags=interpolation,
                borderMode=border_mode,
            )
        return cv2.warpAffine(
            frame,
            matrix.astype(np.float32),
            (w, h),
            flags=interpolation,
            borderMode=border_mode,
        )

    @staticmethod
    def warp_mask(mask: np.ndarray, matrix: np.ndarray | None) -> np.ndarray:
        if matrix is None:
            return mask
        return GlobalMotionCompensator.warp_with_matrix(
            mask,
            matrix,
            interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
        )

    def warp_prev(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray | None,
        loss_mask: np.ndarray,
        prev_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if prev_bgr is None or prev_bgr.shape != corrupted_bgr.shape:
            return corrupted_bgr
        if self.use_homography:
            mat = self.estimate_homography(corrupted_bgr, prev_bgr, loss_mask, prev_mask=prev_mask)
        else:
            mat = self.estimate_affine(corrupted_bgr, prev_bgr, loss_mask, prev_mask=prev_mask)
        if mat is None:
            return prev_bgr
        return self.warp_with_matrix(prev_bgr, mat)

    def conceal(
        self,
        corrupted_bgr: np.ndarray,
        prev_bgr: np.ndarray | None,
        loss_mask: np.ndarray,
        prev_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        mask_u8 = self._to_mask_u8(loss_mask)
        if cv2.countNonZero(mask_u8) == 0:
            return corrupted_bgr
        warped = self.warp_prev(corrupted_bgr, prev_bgr, mask_u8, prev_mask=prev_mask)
        out = corrupted_bgr.copy()
        cv2.copyTo(warped, mask_u8, out)
        return out
