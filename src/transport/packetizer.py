from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.transport.protocol import (
    DEFAULT_MAX_PAYLOAD_BYTES,
    TilePacket,
    pack_packet,
)


@dataclass(slots=True)
class ReassembledFrame:
    frame_id: int
    image: np.ndarray          # (H, W, 3) BGR
    loss_mask: np.ndarray      # (H, W) uint8; 255 = kayıp piksel, 0 = sağlam
    received_tiles: int
    total_tiles: int

    @property
    def tile_loss_rate(self) -> float:
        if self.total_tiles == 0:
            return 0.0
        return 1.0 - (self.received_tiles / self.total_tiles)


def tile_bounds(h: int, w: int, rows: int, cols: int, tile_id: int) -> tuple[int, int, int, int]:
    """Tam kapsama garantili (boşluksuz/taşmasız) blok koordinatları: (y1, y2, x1, x2)."""
    r, c = divmod(tile_id, cols)
    y1 = (r * h) // rows
    y2 = ((r + 1) * h) // rows
    x1 = (c * w) // cols
    x2 = ((c + 1) * w) // cols
    return y1, y2, x1, x2


class TilePacketizer:
    def __init__(
        self,
        grid_rows: int = 8,
        grid_cols: int = 8,
        jpeg_quality: int = 75,
        min_quality: int = 35,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        resize_width: int | None = 960,
    ) -> None:
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.jpeg_quality = jpeg_quality
        self.min_quality = min_quality
        self.max_payload_bytes = max_payload_bytes
        self.resize_width = resize_width

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.resize_width is None or frame.shape[1] <= self.resize_width:
            return frame
        h, w = frame.shape[:2]
        scale = self.resize_width / float(w)
        new_h = max(1, int(round(h * scale)) // 2 * 2)  # H.264/codec uyumu için çift sayı
        return cv2.resize(frame, (self.resize_width, new_h), interpolation=cv2.INTER_AREA)

    def _encode_tile(self, tile: np.ndarray) -> bytes:
        q = self.jpeg_quality
        payload = b""
        while True:
            ok, buf = cv2.imencode(".jpg", tile, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if not ok:
                raise RuntimeError("Tile JPEG kodlaması başarısız oldu.")
            payload = buf.tobytes()
            if len(payload) <= self.max_payload_bytes or q <= self.min_quality:
                return payload
            q = max(self.min_quality, q - 15)

    def packetize(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp_us: int | None = None,
    ) -> list[bytes]:
        img = self._prepare_frame(frame)
        h, w = img.shape[:2]
        ts = timestamp_us if timestamp_us is not None else time.time_ns() // 1000
        total_tiles = self.grid_rows * self.grid_cols

        datagrams: list[bytes] = []
        for tile_id in range(total_tiles):
            y1, y2, x1, x2 = tile_bounds(h, w, self.grid_rows, self.grid_cols, tile_id)
            payload = self._encode_tile(img[y1:y2, x1:x2])
            pkt = TilePacket(
                frame_id=frame_id,
                tile_id=tile_id,
                total_tiles=total_tiles,
                grid_rows=self.grid_rows,
                grid_cols=self.grid_cols,
                frame_w=w,
                frame_h=h,
                timestamp_us=ts,
                payload=payload,
            )
            datagrams.append(pack_packet(pkt))
        return datagrams

    @staticmethod
    def reassemble(
        packets: list[TilePacket],
        frame_id: int,
        frame_shape: tuple[int, int] | None = None,
        grid_shape: tuple[int, int] | None = None,
        prev_frame: np.ndarray | None = None,
        concealment: str = "zero",  # "zero" (siyah) | "prev" (önceki kareden kopya)
    ) -> ReassembledFrame:
        if packets:
            ref = packets[0]
            h, w = ref.frame_h, ref.frame_w
            rows, cols = ref.grid_rows, ref.grid_cols
        elif frame_shape is not None and grid_shape is not None:
            h, w = frame_shape
            rows, cols = grid_shape
        else:
            raise ValueError("Hiç paket yoksa frame_shape ve grid_shape verilmelidir.")

        if concealment == "prev" and prev_frame is not None and prev_frame.shape[:2] == (h, w):
            canvas = prev_frame.copy()
        else:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        loss_mask = np.full((h, w), 255, dtype=np.uint8)
        total_tiles = rows * cols
        seen: set[int] = set()

        for pkt in packets:
            if pkt.tile_id in seen or not (0 <= pkt.tile_id < total_tiles):
                continue
            y1, y2, x1, x2 = tile_bounds(h, w, rows, cols, pkt.tile_id)
            tile_img = cv2.imdecode(np.frombuffer(pkt.payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if tile_img is None:
                continue
            if tile_img.shape[:2] != (y2 - y1, x2 - x1):
                tile_img = cv2.resize(tile_img, (x2 - x1, y2 - y1))
            canvas[y1:y2, x1:x2] = tile_img
            loss_mask[y1:y2, x1:x2] = 0
            seen.add(pkt.tile_id)

        return ReassembledFrame(
            frame_id=frame_id,
            image=canvas,
            loss_mask=loss_mask,
            received_tiles=len(seen),
            total_tiles=total_tiles,
        )