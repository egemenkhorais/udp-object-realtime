from __future__ import annotations

import socket
import time

import numpy as np

from src.transport.channel import ChannelConfig, LossChannel
from src.transport.packetizer import TilePacketizer
from src.transport.protocol import TilePacket, pack_packet


class UDPVideoSender:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5005,
        packetizer: TilePacketizer | None = None,
        channel_config: ChannelConfig | None = None,
        target_fps: float = 30.0,
        inter_packet_delay_us: int = 100,
    ) -> None:
        self.addr = (host, port)
        self.packetizer = packetizer or TilePacketizer()
        self.channel = LossChannel(channel_config or ChannelConfig())
        self.target_fps = target_fps
        self.inter_packet_delay_s = max(inter_packet_delay_us, 0) / 1_000_000.0

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)

        self.frames_sent = 0
        self.bytes_sent = 0
        self.max_datagram_bytes = 0

    def send_frame(
        self,
        frame: np.ndarray,
        frame_id: int,
        roi_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[int, int]:
        """Kareyi UDP blokları hâlinde gönderir. (gönderilen_paket, toplam_paket) döner."""
        t0 = time.perf_counter()
        datagrams = self.packetizer.packetize(frame, frame_id=frame_id, roi_boxes=roi_boxes)
        sent = 0

        for dg in datagrams:
            if len(dg) > self.max_datagram_bytes:
                self.max_datagram_bytes = len(dg)
            if self.channel.should_drop():
                continue
            self._sock.sendto(dg, self.addr)
            sent += 1
            self.bytes_sent += len(dg)
            if self.inter_packet_delay_s > 0:
                time.sleep(self.inter_packet_delay_s)

        self.frames_sent += 1

        if self.target_fps > 0:
            budget = 1.0 / self.target_fps
            remaining = budget - (time.perf_counter() - t0)
            if remaining > 0:
                time.sleep(remaining)

        return sent, len(datagrams)

    def send_eos(self) -> None:
        """Alıcıya akışın bittiğini bildiren kontrol paketi (total_tiles=0)."""
        eos = TilePacket(
            frame_id=0xFFFFFFFF,
            tile_id=0,
            total_tiles=0,
            grid_rows=0,
            grid_cols=0,
            frame_w=0,
            frame_h=0,
            timestamp_us=time.time_ns() // 1000,
            payload=b"",
        )
        raw = pack_packet(eos)
        for _ in range(3):
            self._sock.sendto(raw, self.addr)
            time.sleep(0.005)

    def close(self) -> None:
        self._sock.close()