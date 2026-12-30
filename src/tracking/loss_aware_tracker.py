from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Tuple

import cv2
import numpy as np

from src.core.schemas import Detection, FrameResult
from src.evaluation.mot_eval import _linear_sum_assignment, compute_iou_matrix


def _xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    w = max(1e-3, x2 - x1)
    h = max(1e-3, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    a = w / h
    return np.array([cx, cy, a, h], dtype=np.float64)


def _xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = xyah[:4]
    h = max(1.0, float(h))
    a = max(0.05, min(20.0, float(a)))
    w = a * h
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def _mask_overlap_ratio(box: np.ndarray, loss_mask: np.ndarray | None) -> float:
    if loss_mask is None:
        return 0.0
    h, w = loss_mask.shape[:2]
    x1 = max(0, min(w, int(round(float(box[0])))))
    y1 = max(0, min(h, int(round(float(box[1])))))
    x2 = max(0, min(w, int(round(float(box[2])))))
    y2 = max(0, min(h, int(round(float(box[3])))))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float((loss_mask[y1:y2, x1:x2] > 0).mean())


def _compute_hsv_appearance(frame: np.ndarray | None, box: np.ndarray) -> np.ndarray | None:
    if frame is None:
        return None
    h, w = frame.shape[:2]
    x1 = max(0, min(w, int(round(float(box[0])))))
    y1 = max(0, min(h, int(round(float(box[1])))))
    x2 = max(0, min(w, int(round(float(box[2])))))
    y2 = max(0, min(h, int(round(float(box[3])))))
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return None
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm > 1e-6:
        feat /= norm
    return feat


class _KalmanBoxFilter:
    """8-state constant-velocity Kalman filter: [cx, cy, a, h, vx, vy, va, vh]."""

    _F = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0
    _H = np.eye(4, 8, dtype=np.float64)

    def __init__(self, xyah: np.ndarray) -> None:
        self.std_pos = 1.0 / 20.0
        self.std_vel = 1.0 / 160.0
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = xyah
        std = np.array(
            [
                2 * self.std_pos * xyah[3],
                2 * self.std_pos * xyah[3],
                1e-2,
                2 * self.std_pos * xyah[3],
                10 * self.std_vel * xyah[3],
                10 * self.std_vel * xyah[3],
                1e-5,
                10 * self.std_vel * xyah[3],
            ],
            dtype=np.float64,
        )
        self.cov = np.diag(std * std)

    def apply_gmc(self, matrix: np.ndarray) -> None:
        """Warps Kalman state through 3x3 Homography or 2x3 Affine camera motion matrix."""
        if matrix.shape == (2, 3):
            H = np.eye(3, dtype=np.float64)
            H[:2, :] = matrix.astype(np.float64)
        elif matrix.shape == (3, 3):
            H = matrix.astype(np.float64)
        else:
            return

        box = _xyah_to_xyxy(self.mean)
        corners = np.array(
            [
                [box[0], box[1], 1.0],
                [box[2], box[1], 1.0],
                [box[2], box[3], 1.0],
                [box[0], box[3], 1.0],
            ],
            dtype=np.float64,
        )
        warped = (H @ corners.T).T
        denom = np.where(np.abs(warped[:, 2:3]) > 1e-6, warped[:, 2:3], 1.0)
        pts = warped[:, :2] / denom
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        self.mean[:4] = _xyxy_to_xyah(np.array([x1, y1, x2, y2], dtype=np.float64))

        # Transform velocity vector by linear Jacobian approximation
        A = H[:2, :2]
        v = A @ self.mean[4:6]
        self.mean[4:6] = v * 0.9  # slight damping for numerical stability

    def predict(self) -> np.ndarray:
        h = max(1.0, float(self.mean[3]))
        std_q = np.array(
            [
                self.std_pos * h,
                self.std_pos * h,
                1e-2,
                self.std_pos * h,
                self.std_vel * h,
                self.std_vel * h,
                1e-5,
                self.std_vel * h,
            ],
            dtype=np.float64,
        )
        Q = np.diag(std_q * std_q)
        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + Q
        return _xyah_to_xyxy(self.mean)

    def update(self, box_xyxy: np.ndarray) -> None:
        z = _xyxy_to_xyah(box_xyxy)
        h = max(1.0, float(self.mean[3]))
        std_r = np.array(
            [self.std_pos * h, self.std_pos * h, 1e-1, self.std_pos * h],
            dtype=np.float64,
        )
        R = np.diag(std_r * std_r)
        S = self._H @ self.cov @ self._H.T + R
        K = self.cov @ self._H.T @ np.linalg.inv(S)
        innovation = z - self._H @ self.mean
        self.mean = self.mean + K @ innovation
        I_KH = np.eye(8, dtype=np.float64) - K @ self._H
        self.cov = I_KH @ self.cov

    @property
    def box(self) -> np.ndarray:
        return _xyah_to_xyxy(self.mean)


@dataclass
class _Track:
    track_id: int
    kf: _KalmanBoxFilter
    class_id: int
    class_name: str
    confidence: float
    appearance: np.ndarray | None = None
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    frozen_frames: int = 0
    last_mask_ratio: float = 0.0
    is_lost: bool = False
    extra: dict = field(default_factory=dict)

    def update_appearance(self, feat: np.ndarray | None, ema: float = 0.85) -> None:
        if feat is None:
            return
        if self.appearance is None:
            self.appearance = feat
        else:
            blended = ema * self.appearance + (1.0 - ema) * feat
            norm = float(np.linalg.norm(blended))
            self.appearance = blended / norm if norm > 1e-6 else feat


class LossAwareUAVTracker:
    """
    AeroStream-Vision v2 Loss-Mask-Aware + GMC-Integrated Multi-Object Tracker:
      1) Free GMC Integration: Warps all Kalman track states using the shared 3x3
         Homography (or 2x3 Affine) already estimated by the concealer.
      2) Loss-Mask Occlusion Freeze: Active tracks heavily occluded by packet loss
         freeze their deletion age counter and coast smoothly via GMC + velocity.
      3) Ghost-Birth Suppression: Unmatched detections inside concealed/lost tiles
         must pass a stricter activation threshold to spawn a new track ID.
      4) Optional lightweight HSV Appearance Re-ID cost to bridge burst dropouts.
      5) Exposes `get_active_boxes()` for Transport v2 ROI-FEC feedback.
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.35,
        ghost_activation_threshold: float = 0.60,
        low_conf_threshold: float = 0.10,
        lost_track_buffer: int = 45,
        iou_threshold: float = 0.25,
        low_iou_threshold: float = 0.45,
        mask_freeze_ratio: float = 0.45,
        mask_ghost_ratio: float = 0.30,
        max_frozen_frames: int = 15,
        use_reid: bool = True,
        reid_weight: float = 0.20,
        frame_rate: int = 30,
        trail_length: int = 20,
    ) -> None:
        self.high_thresh = track_activation_threshold
        self.ghost_thresh = ghost_activation_threshold
        self.low_thresh = low_conf_threshold
        self.lost_buffer = lost_track_buffer
        self.iou_thresh = iou_threshold
        self.low_iou_thresh = low_iou_threshold
        self.mask_freeze_ratio = mask_freeze_ratio
        self.mask_ghost_ratio = mask_ghost_ratio
        self.max_frozen_frames = max_frozen_frames
        self.use_reid = use_reid
        self.reid_weight = reid_weight
        self.frame_rate = frame_rate
        self.trail_length = trail_length

        self._next_id = 1
        self._tracks: list[_Track] = []
        self.trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.trail_length)
        )
        self.frozen_events = 0
        self.suppressed_ghosts = 0

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self.trails.clear()
        self.frozen_events = 0
        self.suppressed_ghosts = 0

    def get_active_boxes(self) -> list[tuple[float, float, float, float]]:
        """Returns predicted boxes of active/recently-frozen tracks for ROI-FEC feedback."""
        out: list[tuple[float, float, float, float]] = []
        for t in self._tracks:
            if t.time_since_update <= 2 or t.frozen_frames > 0:
                b = t.kf.box
                out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        return out

    def _match(
        self,
        tracks: list[_Track],
        det_boxes: np.ndarray,
        det_feats: list[np.ndarray | None],
        iou_thresh: float,
        use_reid: bool,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or len(det_boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(det_boxes)))

        trk_boxes = np.array([t.kf.box for t in tracks], dtype=np.float64)
        iou_mat = compute_iou_matrix(trk_boxes, det_boxes)
        cost = 1.0 - iou_mat

        if use_reid and self.reid_weight > 0.0:
            app_cost = np.zeros_like(cost)
            for i, t in enumerate(tracks):
                if t.appearance is None:
                    continue
                for j, f in enumerate(det_feats):
                    if f is not None:
                        sim = float(np.dot(t.appearance, f))
                        app_cost[i, j] = 1.0 - max(0.0, sim)
            cost = (1.0 - self.reid_weight) * cost + self.reid_weight * app_cost

        # Gate pairs below IoU threshold
        cost_gated = np.where(iou_mat >= iou_thresh, cost, 1e6)
        r_ind, c_ind = _linear_sum_assignment(cost_gated)

        matched: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in zip(r_ind, c_ind):
            if iou_mat[r, c] >= iou_thresh:
                matched.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(det_boxes)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def update(
        self,
        frame_result: FrameResult,
        homography: np.ndarray | None = None,
        loss_mask: np.ndarray | None = None,
        frame: np.ndarray | None = None,
    ) -> FrameResult:
        # 1. GMC warp + Kalman predict for all existing tracks
        for t in self._tracks:
            if homography is not None:
                t.kf.apply_gmc(homography)
            t.kf.predict()
            t.age += 1

        # 2. Partition detections into high-conf and low-conf (ByteTrack 2-stage)
        high_dets = [d for d in frame_result.detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in frame_result.detections if self.low_thresh <= d.confidence < self.high_thresh]

        high_boxes = (
            np.array([[d.x1, d.y1, d.x2, d.y2] for d in high_dets], dtype=np.float64)
            if high_dets
            else np.empty((0, 4), dtype=np.float64)
        )
        low_boxes = (
            np.array([[d.x1, d.y1, d.x2, d.y2] for d in low_dets], dtype=np.float64)
            if low_dets
            else np.empty((0, 4), dtype=np.float64)
        )

        use_app = self.use_reid and (frame is not None)
        high_feats = [_compute_hsv_appearance(frame, b) if use_app else None for b in high_boxes]

        # 3. Stage 1 match: all tracks (active + lost) vs high-conf detections
        matched_1, unmatched_t_idx, unmatched_h_idx = self._match(
            self._tracks,
            high_boxes,
            high_feats,
            iou_thresh=self.iou_thresh,
            use_reid=use_app,
        )

        matched_tracks: set[int] = set()
        for ti, di in matched_1:
            t = self._tracks[ti]
            d = high_dets[di]
            t.kf.update(high_boxes[di])
            t.class_id = d.class_id
            t.class_name = d.class_name
            t.confidence = d.confidence
            t.update_appearance(high_feats[di])
            t.hits += 1
            t.time_since_update = 0
            t.frozen_frames = 0
            t.is_lost = False
            matched_tracks.add(ti)

        # 4. Stage 2 match: remaining ACTIVE tracks vs low-conf detections
        active_rem = [ti for ti in unmatched_t_idx if not self._tracks[ti].is_lost]
        rem_tracks = [self._tracks[ti] for ti in active_rem]
        matched_2, _, _ = self._match(
            rem_tracks,
            low_boxes,
            [None] * len(low_boxes),
            iou_thresh=self.low_iou_thresh,
            use_reid=False,
        )
        for ri, di in matched_2:
            ti = active_rem[ri]
            t = self._tracks[ti]
            d = low_dets[di]
            t.kf.update(low_boxes[di])
            t.confidence = d.confidence
            t.hits += 1
            t.time_since_update = 0
            t.frozen_frames = 0
            t.is_lost = False
            matched_tracks.add(ti)

        # 5. Update unmatched tracks with Loss-Mask Occlusion Freeze
        surviving: list[_Track] = []
        for ti, t in enumerate(self._tracks):
            if ti in matched_tracks:
                surviving.append(t)
                continue
            pred_box = t.kf.box
            m_ratio = _mask_overlap_ratio(pred_box, loss_mask)
            t.last_mask_ratio = m_ratio
            if m_ratio >= self.mask_freeze_ratio and t.frozen_frames < self.max_frozen_frames:
                # Freeze track aging while occluded by packet loss!
                t.frozen_frames += 1
                self.frozen_events += 1
                surviving.append(t)
            else:
                t.time_since_update += 1
                t.is_lost = True
                if t.time_since_update <= self.lost_buffer:
                    surviving.append(t)
        self._tracks = surviving

        # 6. Spawn new tracks from unmatched high-conf detections (with ghost suppression)
        for di in unmatched_h_idx:
            d = high_dets[di]
            box = high_boxes[di]
            m_ratio = _mask_overlap_ratio(box, loss_mask)
            if m_ratio >= self.mask_ghost_ratio and d.confidence < self.ghost_thresh:
                self.suppressed_ghosts += 1
                continue
            trk = _Track(
                track_id=self._next_id,
                kf=_KalmanBoxFilter(_xyxy_to_xyah(box)),
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                appearance=high_feats[di],
                last_mask_ratio=m_ratio,
            )
            self._next_id += 1
            self._tracks.append(trk)

        # 7. Emit currently active (updated this frame) tracks
        tracked_dets: list[Detection] = []
        for t in self._tracks:
            if t.time_since_update == 0 and t.frozen_frames == 0:
                x1, y1, x2, y2 = t.kf.box.tolist()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                self.trails[t.track_id].append((cx, cy))
                tracked_dets.append(
                    Detection(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        confidence=float(t.confidence),
                        class_id=int(t.class_id),
                        class_name=t.class_name,
                        track_id=int(t.track_id),
                    )
                )

        frame_result.detections = tracked_dets
        return frame_result
