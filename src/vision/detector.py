import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from src.core.config import resolve_device
from src.core.schemas import Detection, FrameResult


class UAVDetector:
    def __init__(
        self,
        weights: str | Path = "yolo11n.pt",
        device: str = "auto",
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        half: bool = False,
    ) -> None:
        self.device = resolve_device(device)
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.half = bool(half and str(self.device).startswith("cuda"))
        self.model = YOLO(str(weights))
        self.class_names: dict[int, str] = self.model.names

    def warmup(self) -> None:
        """İlk karedeki model/GPU başlatma gecikmesini ortadan kaldırır."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model.predict(
            source=dummy,
            imgsz=self.imgsz,
            device=self.device,
            half=self.half,
            verbose=False,
        )

    def _parse_results(
        self,
        results,
        width: int,
        height: int,
        frame_id: int,
        elapsed_ms: float,
        scale_xy: tuple[float, float] = (1.0, 1.0),
        pad_xy: tuple[float, float] = (0.0, 0.0),
    ) -> FrameResult:
        detections: list[Detection] = []
        sx, sy = scale_xy
        px, py = pad_xy

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.cpu().numpy()
            conf_list = boxes.conf.cpu().numpy()
            cls_list = boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_list, conf_list, cls_list):
                ox1 = max(0.0, min(float(width), (float(x1) - px) / sx))
                oy1 = max(0.0, min(float(height), (float(y1) - py) / sy))
                ox2 = max(0.0, min(float(width), (float(x2) - px) / sx))
                oy2 = max(0.0, min(float(height), (float(y2) - py) / sy))
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                detections.append(
                    Detection(
                        x1=ox1,
                        y1=oy1,
                        x2=ox2,
                        y2=oy2,
                        confidence=float(conf),
                        class_id=int(cls_id),
                        class_name=self.class_names.get(int(cls_id), str(cls_id)),
                    )
                )

        return FrameResult(
            frame_id=frame_id,
            width=width,
            height=height,
            inference_ms=elapsed_ms,
            detections=detections,
        )

    def predict(self, frame: np.ndarray, frame_id: int = 0) -> FrameResult:
        height, width = frame.shape[:2]
        start = time.perf_counter()

        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            half=self.half,
            verbose=False,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return self._parse_results(results, width, height, frame_id, elapsed_ms)

    @torch.inference_mode()
    def predict_tensor(
        self,
        img_bchw_01: torch.Tensor,
        orig_shape: tuple[int, int],
        frame_id: int = 0,
    ) -> FrameResult:
        """
        Zero-copy GPU inference from a (1, 3, H, W) RGB float [0, 1] tensor.
        Letterboxes directly on GPU to (self.imgsz, self.imgsz) so TensorRT and
        PyTorch models run without redundant CPU-GPU round-trips.
        """
        orig_h, orig_w = orig_shape
        _, _, h, w = img_bchw_01.shape
        start = time.perf_counter()

        r = min(self.imgsz / float(h), self.imgsz / float(w))
        new_h = max(1, int(round(h * r)))
        new_w = max(1, int(round(w * r)))
        resized = F.interpolate(img_bchw_01, size=(new_h, new_w), mode="bilinear", align_corners=False)

        pad_h = self.imgsz - new_h
        pad_w = self.imgsz - new_w
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        canvas = F.pad(resized, (left, right, top, bottom), mode="constant", value=114.0 / 255.0)

        results = self.model.predict(
            source=canvas,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            half=self.half,
            verbose=False,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        sx = new_w / float(orig_w)
        sy = new_h / float(orig_h)
        return self._parse_results(
            results,
            orig_w,
            orig_h,
            frame_id,
            elapsed_ms,
            scale_xy=(sx, sy),
            pad_xy=(float(left), float(top)),
        )

    @staticmethod
    def draw(
        frame: np.ndarray,
        result: FrameResult,
        trails: dict[int, Sequence[tuple[int, int]]] | None = None,
    ) -> np.ndarray:
        canvas = frame.copy()
        tracked_count = 0

        for det in result.detections:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            color_key = det.track_id if det.track_id is not None else det.class_id
            color = (
                (color_key * 67 + 80) % 175 + 80,
                (color_key * 131 + 80) % 175 + 80,
                220,
            )

            # Yörünge (trajectory) çizimi — kutunun altında kalsın diye önce çizilir
            if trails and det.track_id is not None and det.track_id in trails:
                pts = np.array(trails[det.track_id], dtype=np.int32)
                if len(pts) >= 2:
                    cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            if det.track_id is not None:
                tracked_count += 1
                label = f"#{det.track_id} {label}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 2, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

        hud = (
            f"Frame: {result.frame_id} | Det: {len(result.detections)}"
            + (f" (Trk: {tracked_count})" if tracked_count > 0 else "")
            + f" | {result.inference_ms:.1f} ms ({result.fps:.1f} FPS)"
        )
        (hud_w, _), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(canvas, (8, 8), (hud_w + 24, 36), (20, 20, 20), -1)
        cv2.putText(canvas, hud, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 140), 1, cv2.LINE_AA)
        return canvas