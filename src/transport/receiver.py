from __future__ import annotations

import socket
import time
from dataclasses import dataclass

import numpy as np

from src.transport.packetizer import ReassembledFrame, TilePacketizer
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
    ) -> None:
        self.frame_timeout_s = frame_timeout_ms / 1000.0
        self.idle_timeout_s = idle_timeout_s
        self.concealment = concealment

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self._sock.bind((host, port))
        self._sock.settimeout(0.01)

        self._cur_frame_id: int | None = None
        self._cur_packets: list[TilePacket] = []
        self._cur_start_time: float = 0.0
        self._prev_image: np.ndarray | None = None
        self._eos = False

        self.packets_received = 0
        self.frames_emitted = 0

    def _flush_current(self) -> ReceivedFrameEvent | None:
        if self._cur_frame_id is None or not self._cur_packets:
            self._cur_frame_id = None
            self._cur_packets = []
            return None

        now_us = time.time_ns() // 1000
        send_ts = self._cur_packets[0].timestamp_us
        latency_ms = max(0.0, (now_us - send_ts) / 1000.0)

        rec = TilePacketizer.reassemble(
            packets=self._cur_packets,
            frame_id=self._cur_frame_id,
            prev_frame=self._prev_image,
            concealment=self.concealment,
        )
        self._prev_image = rec.image
        self.frames_emitted += 1

        self._cur_frame_id = None
        self._cur_packets = []
        return ReceivedFrameEvent(frame=rec, latency_ms=latency_ms)

    def _ingest(self, pkt: TilePacket) -> ReceivedFrameEvent | None:
        if pkt.total_tiles == 0:
            self._eos = True
            return self._flush_current()

        if self._cur_frame_id is None:
            self._cur_frame_id = pkt.frame_id
            self._cur_packets = [pkt]
            self._cur_start_time = time.perf_counter()
            if len(self._cur_packets) >= pkt.total_tiles:
                return self._flush_current()
            return None

        if pkt.frame_id < self._cur_frame_id:
            return None

        if pkt.frame_id > self._cur_frame_id:
            event = self._flush_current()
            self._cur_frame_id = pkt.frame_id
            self._cur_packets = [pkt]
            self._cur_start_time = time.perf_counter()
            return event

        self._cur_packets.append(pkt)
        if len(self._cur_packets) >= pkt.total_tiles:
            return self._flush_current()
        return None

    def next_frame(self) -> ReceivedFrameEvent | None:
        """Bir sonraki birleştirilmiş kareyi döner; akış bittiyse None döner."""
        if self._eos:
            return None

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
                if self._cur_frame_id is not None and (now - self._cur_start_time) >= self.frame_timeout_s:
                    return self._flush_current()
                if (now - last_rx_time) >= self.idle_timeout_s:
                    self._eos = True
                    return self._flush_current()
            except ValueError:
                continue

    def close(self) -> None:
        self._sock.close()