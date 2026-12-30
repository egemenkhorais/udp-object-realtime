from __future__ import annotations

import math
import struct
from typing import Iterable

from src.transport.protocol import TilePacket

ROI_PARITY_TILE_ID_BASE = 0xF000  # wire-compatible reserved range (fits uint16)
_LEN_FMT = "!H"
_LEN_SIZE = struct.calcsize(_LEN_FMT)  # 2 bytes


def _xor_bytes(buffers: list[bytes]) -> bytes:
    if not buffers:
        return b""
    max_len = max(len(b) for b in buffers)
    acc = bytearray(max_len)
    for b in buffers:
        for i, val in enumerate(b):
            acc[i] ^= val
    return bytes(acc)


def _encode_member(payload: bytes) -> bytes:
    return struct.pack(_LEN_FMT, len(payload)) + payload


def _decode_member(raw: bytes) -> bytes | None:
    if len(raw) < _LEN_SIZE:
        return None
    (orig_len,) = struct.unpack(_LEN_FMT, raw[:_LEN_SIZE])
    if _LEN_SIZE + orig_len > len(raw):
        return None
    return raw[_LEN_SIZE : _LEN_SIZE + orig_len]


def is_parity_packet(pkt: TilePacket) -> bool:
    return pkt.tile_id >= pkt.total_tiles


def is_roi_parity_packet(pkt: TilePacket) -> bool:
    return pkt.tile_id >= ROI_PARITY_TILE_ID_BASE


def make_group_order(total_tiles: int, interleave_map: list[int] | None = None) -> list[int]:
    if interleave_map is not None and len(interleave_map) == total_tiles:
        return list(interleave_map)
    return list(range(total_tiles))


def encode_fec_packets(
    data_packets: list[TilePacket],
    group_size: int = 8,
    roi_tile_ids: Iterable[int] | None = None,
    max_roi_group: int = 8,
) -> list[TilePacket]:
    """
    Systematic XOR-FEC parity generator.
    Expects `data_packets` already ordered in transmission order (e.g. interleaved).
    - Regular parity packets get `tile_id = total_tiles + group_idx`.
    - Optional ROI parity packets get `tile_id = ROI_PARITY_TILE_ID_BASE + roi_idx`
      with self-describing member ID header: [1B count][count * 2B tile_id][XOR payload].
    """
    if not data_packets:
        return []

    ref = data_packets[0]
    total_tiles = ref.total_tiles
    parity_packets: list[TilePacket] = []

    if group_size > 0:
        num_groups = math.ceil(len(data_packets) / group_size)
        for g in range(num_groups):
            grp = data_packets[g * group_size : (g + 1) * group_size]
            if len(grp) < 2:
                continue
            encoded = [_encode_member(p.payload) for p in grp]
            parity_payload = _xor_bytes(encoded)
            parity_packets.append(
                TilePacket(
                    frame_id=ref.frame_id,
                    tile_id=total_tiles + g,
                    total_tiles=total_tiles,
                    grid_rows=ref.grid_rows,
                    grid_cols=ref.grid_cols,
                    frame_w=ref.frame_w,
                    frame_h=ref.frame_h,
                    timestamp_us=ref.timestamp_us,
                    payload=parity_payload,
                )
            )

    if roi_tile_ids:
        roi_set = set(roi_tile_ids)
        roi_pkts = [p for p in data_packets if p.tile_id in roi_set]
        if roi_pkts:
            roi_idx = 0
            # Note: single-tile ROI uses duplicate copy with same ROI header for simplicity
            for start in range(0, len(roi_pkts), max(1, max_roi_group)):
                grp = roi_pkts[start : start + max(1, max_roi_group)]
                member_ids = [p.tile_id for p in grp]
                header = struct.pack("!B", len(member_ids)) + b"".join(
                    struct.pack("!H", tid) for tid in member_ids
                )
                parity_payload = header + _xor_bytes([_encode_member(p.payload) for p in grp])
                parity_packets.append(
                    TilePacket(
                        frame_id=ref.frame_id,
                        tile_id=ROI_PARITY_TILE_ID_BASE + roi_idx,
                        total_tiles=total_tiles,
                        grid_rows=ref.grid_rows,
                        grid_cols=ref.grid_cols,
                        frame_w=ref.frame_w,
                        frame_h=ref.frame_h,
                        timestamp_us=ref.timestamp_us,
                        payload=parity_payload,
                    )
                )
                roi_idx += 1

    return parity_packets


def _clone_recovered_packet(ref: TilePacket, tile_id: int, payload: bytes) -> TilePacket:
    return TilePacket(
        frame_id=ref.frame_id,
        tile_id=tile_id,
        total_tiles=ref.total_tiles,
        grid_rows=ref.grid_rows,
        grid_cols=ref.grid_cols,
        frame_w=ref.frame_w,
        frame_h=ref.frame_h,
        timestamp_us=ref.timestamp_us,
        payload=payload,
    )


def recover_packets(
    received: list[TilePacket],
    total_tiles: int,
    group_size: int = 8,
    interleave_map: list[int] | None = None,
) -> tuple[list[TilePacket], int]:
    """
    Reconstructs missing data tiles using systematic XOR-FEC parity packets
    (both regular group parity and self-describing ROI parity).
    Runs iteratively so a rescue from ROI parity can unlock a group parity rescue (and vice versa).
    Returns: (unique_data_packets, num_recovered).
    """
    data_map: dict[int, TilePacket] = {}
    group_parity: dict[int, TilePacket] = {}
    roi_parity: list[tuple[list[int], bytes, TilePacket]] = []

    for pkt in received:
        if pkt.tile_id < total_tiles:
            if pkt.tile_id not in data_map:
                data_map[pkt.tile_id] = pkt
        elif pkt.tile_id >= ROI_PARITY_TILE_ID_BASE:
            raw = pkt.payload
            if len(raw) < 1:
                continue
            count = raw[0]
            hdr_len = 1 + 2 * count
            if count == 0 or len(raw) <= hdr_len:
                continue
            member_ids = [
                struct.unpack("!H", raw[1 + 2 * i : 3 + 2 * i])[0]
                for i in range(count)
            ]
            xor_body = raw[hdr_len:]
            roi_parity.append((member_ids, xor_body, pkt))
        else:
            g = pkt.tile_id - total_tiles
            if g not in group_parity:
                group_parity[g] = pkt

    if not group_parity and not roi_parity:
        return list(data_map.values()), 0

    order = make_group_order(total_tiles, interleave_map)
    recovered_count = 0

    # Iterative peeling decoder (stops when no more 1-erasure equations exist)
    changed = True
    while changed:
        changed = False

        # 1) Regular group parity
        if group_size > 0 and group_parity:
            for g, par_pkt in list(group_parity.items()):
                members = order[g * group_size : (g + 1) * group_size]
                if len(members) < 2:
                    continue
                missing = [tid for tid in members if tid not in data_map]
                if len(missing) == 1:
                    target_tid = missing[0]
                    known = [_encode_member(data_map[tid].payload) for tid in members if tid in data_map]
                    rec_raw = _xor_bytes([par_pkt.payload] + known)
                    rec_payload = _decode_member(rec_raw)
                    if rec_payload is not None:
                        data_map[target_tid] = _clone_recovered_packet(par_pkt, target_tid, rec_payload)
                        recovered_count += 1
                        changed = True
                    del group_parity[g]

        # 2) ROI self-describing parity
        if roi_parity:
            remaining_roi = []
            for member_ids, xor_body, par_pkt in roi_parity:
                missing = [tid for tid in member_ids if tid not in data_map]
                if len(missing) == 1:
                    target_tid = missing[0]
                    known = [_encode_member(data_map[tid].payload) for tid in member_ids if tid in data_map]
                    rec_raw = _xor_bytes([xor_body] + known)
                    rec_payload = _decode_member(rec_raw)
                    if rec_payload is not None:
                        data_map[target_tid] = _clone_recovered_packet(par_pkt, target_tid, rec_payload)
                        recovered_count += 1
                        changed = True
                elif len(missing) > 1:
                    remaining_roi.append((member_ids, xor_body, par_pkt))
            roi_parity = remaining_roi

    return list(data_map.values()), recovered_count
