from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.transport.fec import encode_fec_packets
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
    recovered_tiles: int = 0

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


def interleave_order(rows: int, cols: int) -> list[int]:
    """
    Deterministic 2D spatially dispersed tile transmission order.
    Separates even/odd checkerboard parities and applies coprime stepping inside
    each parity set so consecutive transmitted packets (and burst losses of
    length 4..6) have large 2D Manhattan distance across the image.
    """
    total = rows * cols
    if total <= 2:
        return list(range(total))

    evens: list[int] = []
    odds: list[int] = []
    for r in range(rows):
        for c in range(cols):
            tid = r * cols + c
            if (r + c) % 2 == 0:
                evens.append(tid)
            else:
                odds.append(tid)

    def _coprime_perm(items: list[int]) -> list[int]:
        n = len(items)
        if n <= 3:
            return items
        # Choose a stride near ~0.382*n (golden-ratio dispersion) coprime to n
        target = max(2, int(round(n * 0.382)))
        stride = target
        while stride < n and math.gcd(stride, n) != 1:
            stride += 1
        if stride >= n or math.gcd(stride, n) != 1:
            for cand in range(target, 1, -1):
                if math.gcd(cand, n) == 1:
                    stride = cand
                    break
            else:
                stride = 1
        return [items[(i * stride) % n] for i in range(n)]

    # Further verify adjacent elements don't sit next to each other; swap greedily if needed
    def _manhattan(a: int, b: int) -> int:
        ra, ca = divmod(a, cols)
        rb, cb = divmod(b, cols)
        return abs(ra - rb) + abs(ca - cb)

    perm = _coprime_perm(evens) + _coprime_perm(odds)
    # Fix boundary between evens/odds or any rare Manhattan < 2 pair in O(N^2) (N<=256)
    for i in range(len(perm) - 1):
        if _manhattan(perm[i], perm[i + 1]) < 2:
            for j in range(i + 2, len(perm)):
                if _manhattan(perm[i], perm[j]) >= 2 and (
                    j + 1 >= len(perm) or _manhattan(perm[j], perm[i + 1]) >= 2
                ):
                    perm[i + 1], perm[j] = perm[j], perm[i + 1]
                    break
    return perm


def boxes_to_tile_ids(
    boxes: list[tuple[float, float, float, float]],
    frame_h: int,
    frame_w: int,
    rows: int,
    cols: int,
) -> set[int]:
    """Maps (x1, y1, x2, y2) boxes in frame coordinates to overlapping tile IDs."""
    roi_ids: set[int] = set()
    for x1, y1, x2, y2 in boxes:
        if x2 <= x1 or y2 <= y1:
            continue
        c1 = max(0, min(cols - 1, int(x1 * cols / max(frame_w, 1))))
        c2 = max(0, min(cols - 1, int((x2 - 1e-3) * cols / max(frame_w, 1))))
        r1 = max(0, min(rows - 1, int(y1 * rows / max(frame_h, 1))))
        r2 = max(0, min(rows - 1, int((y2 - 1e-3) * rows / max(frame_h, 1))))
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                roi_ids.add(r * cols + c)
    return roi_ids


class TilePacketizer:
    def __init__(
        self,
        grid_rows: int = 8,
        grid_cols: int = 8,
        jpeg_quality: int = 75,
        min_quality: int = 35,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        resize_width: int | None = 960,
        interleave: bool = False,
        fec_group_size: int = 0,
        strict_mtu: bool = True,
    ) -> None:
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.jpeg_quality = jpeg_quality
        self.min_quality = min_quality
        self.max_payload_bytes = max_payload_bytes
        self.resize_width = resize_width
        self.interleave = interleave
        self.fec_group_size = fec_group_size
        self.strict_mtu = strict_mtu
        self._tx_order = (
            interleave_order(grid_rows, grid_cols)
            if interleave
            else list(range(grid_rows * grid_cols))
        )

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.resize_width is None or frame.shape[1] <= self.resize_width:
            return frame
        h, w = frame.shape[:2]
        scale = self.resize_width / float(w)
        new_h = max(1, int(round(h * scale)) // 2 * 2)  # H.264/codec uyumu için çift sayı
        return cv2.resize(frame, (self.resize_width, new_h), interpolation=cv2.INTER_AREA)

    def _encode_tile(self, tile: np.ndarray, payload_budget: int | None = None) -> bytes:
        budget = self.max_payload_bytes if payload_budget is None else payload_budget
        q = self.jpeg_quality
        payload = b""
        while True:
            ok, buf = cv2.imencode(".jpg", tile, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if not ok:
                raise RuntimeError("Tile JPEG kodlaması başarısız oldu.")
            payload = buf.tobytes()
            if len(payload) <= budget or q <= self.min_quality:
                break
            q = max(self.min_quality, q - 15)

        if self.strict_mtu and len(payload) > budget:
            cur = tile
            for _ in range(8):
                th, tw = cur.shape[:2]
                if min(th, tw) <= 16:
                    break
                nw = max(16, int(round(tw * 0.85)))
                nh = max(16, int(round(th * 0.85)))
                cur = cv2.resize(cur, (nw, nh), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", cur, [int(cv2.IMWRITE_JPEG_QUALITY), self.min_quality])
                if not ok:
                    continue
                payload = buf.tobytes()
                if len(payload) <= budget:
                    break
            # Last resort: aggressive low quality at minimum resolution
            if len(payload) > budget:
                cur = cv2.resize(cur, (16, 16), interpolation=cv2.INTER_AREA)
                for q_last in (25, 15, 10, 5):
                    ok, buf = cv2.imencode(".jpg", cur, [int(cv2.IMWRITE_JPEG_QUALITY), q_last])
                    if ok:
                        payload = buf.tobytes()
                        if len(payload) <= budget:
                            break
        return payload

    def packetize_structs(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp_us: int | None = None,
        roi_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> list[TilePacket]:
        img = self._prepare_frame(frame)
        h, w = img.shape[:2]
        ts = timestamp_us if timestamp_us is not None else time.time_ns() // 1000
        total_tiles = self.grid_rows * self.grid_cols

        # Reserve header bytes so systematic XOR-FEC parity packets also obey strict MTU
        data_budget = self.max_payload_bytes
        if self.fec_group_size > 0 and self.strict_mtu:
            data_budget = max(128, self.max_payload_bytes - (18 if roi_boxes else 2))

        data_packets: list[TilePacket] = []
        for tile_id in self._tx_order:
            y1, y2, x1, x2 = tile_bounds(h, w, self.grid_rows, self.grid_cols, tile_id)
            payload = self._encode_tile(img[y1:y2, x1:x2], payload_budget=data_budget)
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
            data_packets.append(pkt)

        if self.fec_group_size > 0 or roi_boxes:
            roi_ids = (
                boxes_to_tile_ids(roi_boxes, h, w, self.grid_rows, self.grid_cols)
                if roi_boxes
                else None
            )
            parity_packets = encode_fec_packets(
                data_packets,
                group_size=self.fec_group_size,
                roi_tile_ids=roi_ids,
            )
            # Interleave parity packets at the end of each group (minimizes burst wipeout of data+parity)
            return data_packets + parity_packets

        return data_packets

    def packetize(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp_us: int | None = None,
        roi_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> list[bytes]:
        return [
            pack_packet(pkt)
            for pkt in self.packetize_structs(
                frame,
                frame_id=frame_id,
                timestamp_us=timestamp_us,
                roi_boxes=roi_boxes,
            )
        ]

    @staticmethod
    def reassemble(
        packets: list[TilePacket],
        frame_id: int,
        frame_shape: tuple[int, int] | None = None,
        grid_shape: tuple[int, int] | None = None,
        prev_frame: np.ndarray | None = None,
        concealment: str = "zero",  # "zero" (siyah) | "prev" (önceki kareden kopya)
        recovered_tiles: int = 0,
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
            recovered_tiles=recovered_tiles,
        )
