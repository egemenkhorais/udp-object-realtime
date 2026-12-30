from __future__ import annotations

import socket
import time
from dataclasses import dataclass

import numpy as np

from src.transport.fec import is_parity_packet, recover_packets
from src.transport.packetizer import ReassembledFrame, TilePacketizer, interleave_order
from src.transport.protocol import TilePacket, unpack_packet


@dataclass(slots=True)
class ReceivedFrameEvent:
    frame: ReassembledFrame
    latency_ms: float


class UDPVideoReceiver:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5005,
        frame_timeout_ms: float = 40.0,
        idle_timeout_s: float = 3.0,
        concealment: str = "zero",  # "zero" | "prev"
        interleave: bool = False,
        fec_group_size: int = 0,
        max_buffered_frames: int = 3,
    ) -> None:
        self.frame_timeout_s = frame_timeout_ms / 1000.0
        self.idle_timeout_s = idle_timeout_s
        self.concealment = concealment
        self.interleave = interleave
        self.fec_group_size = fec_group_size
        self.max_buffered_frames = max(1, max_buffered_frames)

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self._sock.bind((host, port))
        self._sock.settimeout(0.01)

        # Sliding reorder buffer: frame_id -> (start_time, packets, unique_data_ids)
        self._buffers: dict[int, tuple[float, list[TilePacket], set[int]]] = {}
        self._last_emitted_id: int = -1
        self._prev_image: np.ndarray | None = None
        self._eos = False
        self._interleave_cache: dict[tuple[int, int], list[int]] = {}

        self.packets_received = 0
        self.packets_recovered_fec = 0
        self.frames_emitted = 0

    def _get_interleave_map(self, rows: int, cols: int) -> list[int] | None:
        if not self.interleave:
            return None
        key = (rows, cols)
        if key not in self._interleave_cache:
            self._interleave_cache[key] = interleave_order(rows, cols)
        return self._interleave_cache[key]

    def _flush_frame(self, frame_id: int) -> ReceivedFrameEvent | None:
        entry = self._buffers.pop(frame_id, None)
        if entry is None:
            return None
        _, packets, _ = entry
        if not packets:
            return None

        now_us = time.time_ns() // 1000
        send_ts = packets[0].timestamp_us
        latency_ms = max(0.0, (now_us - send_ts) / 1000.0)

        ref = packets[0]
        total_tiles = ref.total_tiles
        umap = self._get_interleave_map(ref.grid_rows, ref.grid_cols)

        has_parity = any(is_parity_packet(p) for p in packets)
        recovered = 0
        if has_parity or self.fec_group_size > 0:
            data_packets, recovered = recover_packets(
                packets,
                total_tiles=total_tiles,
                group_size=self.fec_group_size,
                interleave_map=umap,
            )
            self.packets_recovered_fec += recovered
        else:
            data_packets = packets

        rec = TilePacketizer.reassemble(
            packets=data_packets,
            frame_id=frame_id,
            prev_frame=self._prev_image,
            concealment=self.concealment,
            recovered_tiles=recovered,
        )
        self._prev_image = rec.image
        self._last_emitted_id = max(self._last_emitted_id, frame_id)
        self.frames_emitted += 1
        return ReceivedFrameEvent(frame=rec, latency_ms=latency_ms)

    def _flush_oldest(self) -> ReceivedFrameEvent | None:
        if not self._buffers:
            return None
        oldest_id = min(self._buffers.keys())
        return self._flush_frame(oldest_id)

    def _ingest(self, pkt: TilePacket) -> ReceivedFrameEvent | None:
        if pkt.total_tiles == 0:
            self._eos = True
            return self._flush_oldest()

        fid = pkt.frame_id
        if fid <= self._last_emitted_id:
            return None

        now = time.perf_counter()
        if fid not in self._buffers:
            self._buffers[fid] = (now, [], set())
        start_time, pkts, data_ids = self._buffers[fid]
        pkts.append(pkt)
        if not is_parity_packet(pkt):
            data_ids.add(pkt.tile_id)
        self._buffers[fid] = (start_time, pkts, data_ids)

        # Complete frame at head of buffer emits immediately
        oldest_id = min(self._buffers.keys())
        if len(data_ids) >= pkt.total_tiles and fid == oldest_id:
            return self._flush_frame(fid)

        # Prevent unbounded buffering under heavy loss / reordering
        if len(self._buffers) > self.max_buffered_frames:
            return self._flush_oldest()

        return None

    def next_frame(self) -> ReceivedFrameEvent | None:
        """Bir sonraki birleştirilmiş kareyi döner; akış bittiyse None döner."""
        if self._eos:
            return self._flush_oldest()

        # Check if oldest buffered frame is already complete
        if self._buffers:
            oldest_id = min(self._buffers.keys())
            _, pkts, data_ids = self._buffers[oldest_id]
            if pkts and len(data_ids) >= pkts[0].total_tiles:
                return self._flush_frame(oldest_id)

        last_rx_time = time.perf_counter()

        while True:
            try:
                data, _ = self._sock.recvfrom(65535)
                last_rx_time = time.perf_counter()
                pkt = unpack_packet(data)
                self.packets_received += 1
                event = self._ingest(pkt)
                if event is not None:
                    return event
            except socket.timeout:
                now = time.perf_counter()
                if self._buffers:
                    oldest_id = min(self._buffers.keys())
                    start_t, _, _ = self._buffers[oldest_id]
                    if (now - start_t) >= self.frame_timeout_s:
                        return self._flush_frame(oldest_id)
                if (now - last_rx_time) >= self.idle_timeout_s:
                    self._eos = True
                    return self._flush_oldest()
            except ValueError:
                continue

    def close(self) -> None:
        self._sock.close()
