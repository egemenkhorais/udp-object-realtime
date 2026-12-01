from __future__ import annotations

import struct
from dataclasses import dataclass

MAGIC = b"UV"  # UAV Video
VERSION = 1

# ! = network (big-endian)
# 2s: magic, B: version, I: frame_id, H: tile_id, H: total_tiles,
# B: grid_rows, B: grid_cols, H: frame_w, H: frame_h, Q: timestamp_us, H: payload_len
HEADER_FMT = "!2sBIHHBBHHQH"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 27 bytes

# Ethernet MTU (1500) - IP (20) - UDP (8) = 1472; güvenli üst sınır 1400 byte
DEFAULT_MAX_UDP_BYTES = 1400
DEFAULT_MAX_PAYLOAD_BYTES = DEFAULT_MAX_UDP_BYTES - HEADER_SIZE  # 1373 bytes


@dataclass(slots=True)
class TilePacket:
    frame_id: int
    tile_id: int
    total_tiles: int
    grid_rows: int
    grid_cols: int
    frame_w: int
    frame_h: int
    timestamp_us: int
    payload: bytes


def pack_packet(pkt: TilePacket) -> bytes:
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        pkt.frame_id,
        pkt.tile_id,
        pkt.total_tiles,
        pkt.grid_rows,
        pkt.grid_cols,
        pkt.frame_w,
        pkt.frame_h,
        pkt.timestamp_us,
        len(pkt.payload),
    )
    return header + pkt.payload


def unpack_packet(datagram: bytes) -> TilePacket:
    if len(datagram) < HEADER_SIZE:
        raise ValueError(f"Datagram başlık boyutundan küçük: {len(datagram)} < {HEADER_SIZE}")

    (
        magic,
        version,
        frame_id,
        tile_id,
        total_tiles,
        grid_rows,
        grid_cols,
        frame_w,
        frame_h,
        timestamp_us,
        payload_len,
    ) = struct.unpack(HEADER_FMT, datagram[:HEADER_SIZE])

    if magic != MAGIC:
        raise ValueError(f"Geçersiz paket imzası: {magic!r}")
    if version != VERSION:
        raise ValueError(f"Desteklenmeyen protokol sürümü: {version}")

    payload = datagram[HEADER_SIZE : HEADER_SIZE + payload_len]
    if len(payload) != payload_len:
        raise ValueError(f"Eksik payload: beklenen {payload_len}, gelen {len(payload)}")

    return TilePacket(
        frame_id=frame_id,
        tile_id=tile_id,
        total_tiles=total_tiles,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        frame_w=frame_w,
        frame_h=frame_h,
        timestamp_us=timestamp_us,
        payload=payload,
    )