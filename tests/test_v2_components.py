from __future__ import annotations

import numpy as np
import cv2

from src.concealment.gmc import GlobalMotionCompensator
from src.core.schemas import Detection, FrameResult
from src.evaluation.mot_eval import evaluate_arrays
from src.tracking.loss_aware_tracker import LossAwareUAVTracker
from src.transport.fec import recover_packets
from src.transport.packetizer import TilePacketizer, interleave_order
from src.transport.protocol import DEFAULT_MAX_UDP_BYTES, pack_packet


def test_interleave_dispersion() -> None:
    for rows, cols in [(8, 8), (10, 10), (12, 8)]:
        perm = interleave_order(rows, cols)
        assert len(perm) == rows * cols
        assert set(perm) == set(range(rows * cols)), f"Not a bijection for {rows}x{cols}"
        min_dist = min(
            abs(perm[i] // cols - perm[i + 1] // cols) + abs(perm[i] % cols - perm[i + 1] % cols)
            for i in range(len(perm) - 1)
        )
        assert min_dist >= 2, f"Adjacent pair too close (min_dist={min_dist}) for {rows}x{cols}"
    print("[PASS] test_interleave_dispersion")


def test_strict_mtu_and_fec_recovery() -> None:
    rng = np.random.default_rng(123)
    # Worst-case high-entropy random noise image (hardest to JPEG compress)
    noisy = rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8)

    pktzr = TilePacketizer(
        grid_rows=10,
        grid_cols=10,
        jpeg_quality=75,
        min_quality=30,
        resize_width=960,
        interleave=True,
        fec_group_size=8,
        strict_mtu=True,
    )
    roi_boxes = [(100.0, 100.0, 240.0, 240.0), (500.0, 200.0, 620.0, 360.0)]
    packets = pktzr.packetize_structs(noisy, frame_id=7, roi_boxes=roi_boxes)
    max_dg = max(len(pack_packet(p)) for p in packets)
    assert max_dg <= DEFAULT_MAX_UDP_BYTES, f"MTU exceeded: {max_dg} > {DEFAULT_MAX_UDP_BYTES}"

    # Simulate a 4-packet contiguous burst drop inside transmission order
    imap = interleave_order(10, 10)
    total_tiles = 100
    orig_data = {p.tile_id: p.payload for p in packets if p.tile_id < total_tiles}

    # Drop 1 packet from each of 4 separate FEC groups (groups 0, 1, 2, 3) -> 100% recoverable
    drop_tids = {imap[0], imap[8], imap[16], imap[24]}
    received = [p for p in packets if p.tile_id not in drop_tids]
    rec_data, n_rec = recover_packets(received, total_tiles=total_tiles, group_size=8, interleave_map=imap)
    assert n_rec == 4, f"Expected 4 recovered tiles, got {n_rec}"
    rec_map = {p.tile_id: p.payload for p in rec_data}
    for tid in drop_tids:
        assert rec_map[tid] == orig_data[tid], f"Byte mismatch on recovered tile {tid}"

    # Test ROI parity rescue when 2 tiles drop in the same regular group (1 rescued by ROI!)
    # Find two ROI tile IDs and drop 1 ROI tile + its group neighbor
    roi_tile = next(iter(p.tile_id for p in packets if p.tile_id < total_tiles and imap.index(p.tile_id) < 8))
    group_neighbor = imap[0] if imap[0] != roi_tile else imap[1]
    # Use a deterministic ROI box covering tile_id = imap[0]
    r0, c0 = divmod(imap[0], 10)
    box0 = [(c0 * 96 + 5, r0 * 54 + 5, c0 * 96 + 80, r0 * 54 + 45)]
    packets_roi = pktzr.packetize_structs(noisy, frame_id=8, roi_boxes=box0)
    max_dg_roi = max(len(pack_packet(p)) for p in packets_roi)
    assert max_dg_roi <= DEFAULT_MAX_UDP_BYTES, f"ROI MTU exceeded: {max_dg_roi}"
    received_roi = [p for p in packets_roi if p.tile_id not in {imap[0], imap[1]}]
    rec_roi, n_rec_roi = recover_packets(received_roi, total_tiles=total_tiles, group_size=8, interleave_map=imap)
    # Peeling decoder: ROI parity rescues imap[0], which unlocks group parity to rescue imap[1]!
    assert n_rec_roi == 2, f"Expected iterative peeling recovery of 2 tiles, got {n_rec_roi}"
    print(f"[PASS] test_strict_mtu_and_fec_recovery (max_dg={max_dg} B, peeling rescued 2/2)")


def test_mot_eval_metrics() -> None:
    gt = {
        1: (np.array([1, 2]), np.array([[10, 10, 50, 50], [100, 100, 150, 150]], dtype=np.float64), np.array([3, 3])),
        2: (np.array([1, 2]), np.array([[15, 10, 55, 50], [105, 100, 155, 150]], dtype=np.float64), np.array([3, 3])),
        3: (np.array([1, 2]), np.array([[20, 10, 60, 50], [110, 100, 160, 150]], dtype=np.float64), np.array([3, 3])),
    }
    perfect = evaluate_arrays(gt, gt)
    assert abs(perfect["HOTA"] - 1.0) < 1e-6, perfect
    assert abs(perfect["MOTA"] - 1.0) < 1e-6, perfect
    assert abs(perfect["IDF1"] - 1.0) < 1e-6, perfect
    assert perfect["IDSW"] == 0, perfect

    # Inject 1 IDSW on track 1 at frame 3 + 1 FP on frame 2
    bad = {
        1: (np.array([1, 2]), gt[1][1], np.array([3, 3])),
        2: (np.array([1, 2, 99]), np.vstack([gt[2][1], [300, 300, 340, 340]]), np.array([3, 3, 3])),
        3: (np.array([77, 2]), gt[3][1], np.array([3, 3])),
    }
    m = evaluate_arrays(gt, bad)
    assert m["IDSW"] == 1, f"Expected 1 IDSW, got {m}"
    assert m["FP"] == 1, f"Expected 1 FP, got {m}"
    assert m["HOTA"] < 1.0 and m["MOTA"] < 1.0 and m["IDF1"] < 1.0
    print(f"[PASS] test_mot_eval_metrics (perfect=1.0, bad HOTA={m['HOTA']:.3f}, IDSW={m['IDSW']}, FP={m['FP']})")


def test_gmc_homography_recovery() -> None:
    rng = np.random.default_rng(7)
    base = np.zeros((360, 640, 3), dtype=np.uint8)
    for _ in range(180):
        x = int(rng.integers(20, 620))
        y = int(rng.integers(20, 340))
        r = int(rng.integers(4, 14))
        col = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.rectangle(base, (x, y), (x + r, y + r), col, -1)

    H_true = np.array([[1.0, -0.02, 18.0], [0.02, 1.0, -10.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    curr = cv2.warpPerspective(base, H_true, (640, 360), borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros((360, 640), dtype=np.uint8)
    mask[100:180, 200:320] = 255
    corrupted = curr.copy()
    corrupted[mask > 0] = 0

    gmc = GlobalMotionCompensator(scale=0.5, use_homography=True)
    H_est = gmc.estimate_homography(corrupted, base, mask)
    assert H_est is not None, "Homography estimation failed"
    err_tx = abs(float(H_est[0, 2]) - 18.0)
    err_ty = abs(float(H_est[1, 2]) - (-10.0))
    assert err_tx < 1.5 and err_ty < 1.5, f"Translation error too high: tx={err_tx:.2f}, ty={err_ty:.2f}"
    print(f"[PASS] test_gmc_homography_recovery (err_tx={err_tx:.2f}px, err_ty={err_ty:.2f}px)")


def test_loss_aware_tracker() -> None:
    trk = LossAwareUAVTracker(
        track_activation_threshold=0.35,
        ghost_activation_threshold=0.60,
        lost_track_buffer=2,
        mask_freeze_ratio=0.45,
        mask_ghost_ratio=0.30,
        max_frozen_frames=5,
        use_reid=False,
    )
    # Frame 0: spawn track #1 at (100, 100, 140, 140)
    fr0 = FrameResult(
        frame_id=0, width=640, height=360, inference_ms=5.0,
        detections=[Detection(100, 100, 140, 140, 0.85, 3, "car")],
    )
    r0 = trk.update(fr0)
    assert len(r0.detections) == 1
    tid0 = r0.detections[0].track_id

    # Frame 1..3: track moves +20px X via Homography H, occluded by loss_mask (no detections).
    # Without freeze, lost_track_buffer=2 would delete track #1 by frame 4!
    H_shift = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    for fi in range(1, 4):
        cx = 100 + 20 * fi
        m = np.zeros((360, 640), dtype=np.uint8)
        m[95:145, cx - 5 : cx + 45] = 255
        fr = FrameResult(
            frame_id=fi, width=640, height=360, inference_ms=5.0,
            detections=[
                # Low-confidence ghost inside masked tile -> must be suppressed!
                Detection(float(cx), 100.0, float(cx + 40), 140.0, 0.45, 3, "car") if fi == 1 else None
            ],
        )
        fr.detections = [d for d in fr.detections if d is not None]
        if fi == 1:
            # Put ghost somewhere unrelated inside mask so it doesn't match track #1
            m[200:250, 300:360] = 255
            fr.detections = [Detection(305.0, 205.0, 345.0, 245.0, 0.45, 3, "car")]
        trk.update(fr, homography=H_shift, loss_mask=m)

    assert trk.suppressed_ghosts >= 1, "Ghost detection inside mask was not suppressed!"
    assert trk.frozen_events >= 2, f"Expected frozen occlusion events, got {trk.frozen_events}"

    # Frame 4: detection reappears at (180, 100, 220, 140) -> MUST keep original track ID!
    fr4 = FrameResult(
        frame_id=4, width=640, height=360, inference_ms=5.0,
        detections=[Detection(180.0, 100.0, 220.0, 140.0, 0.85, 3, "car")],
    )
    r4 = trk.update(fr4, homography=H_shift, loss_mask=np.zeros((360, 640), dtype=np.uint8))
    assert len(r4.detections) == 1 and r4.detections[0].track_id == tid0, (
        f"Expected track ID {tid0} preserved after burst occlusion, got {r4.detections}"
    )
    assert len(trk.get_active_boxes()) == 1
    print(f"[PASS] test_loss_aware_tracker (ID {tid0} survived, frozen={trk.frozen_events}, ghosts_blocked={trk.suppressed_ghosts})")


if __name__ == "__main__":
    test_interleave_dispersion()
    test_strict_mtu_and_fec_recovery()
    test_mot_eval_metrics()
    test_gmc_homography_recovery()
    test_loss_aware_tracker()
    print("\nALL V2 UNIT TESTS PASSED!")
