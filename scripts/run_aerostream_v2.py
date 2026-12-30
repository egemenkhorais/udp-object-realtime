from __future__ import annotations

import argparse
import json
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.concealment.gmc import GlobalMotionCompensator
from src.evaluation.mot_eval import evaluate_sequence, write_mot_predictions
from src.tracking import LossAwareUAVTracker, UAVTracker
from src.transport import (
    ChannelConfig,
    TilePacketizer,
    UDPVideoReceiver,
    UDPVideoSender,
)
from src.vision.detector import UAVDetector


def iter_source_frames(source: Path):
    if source.is_dir():
        files = sorted(
            p for p in source.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for idx, p in enumerate(files):
            frame = cv2.imread(str(p))
            if frame is not None:
                yield idx, frame
    else:
        cap = cv2.VideoCapture(str(source))
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, frame
                idx += 1
        finally:
            cap.release()


def _probe_source_shape(source: Path) -> tuple[int, int]:
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            raise FileNotFoundError(f"Görsel bulunamadı: {source}")
        img = cv2.imread(str(files[0]))
        return img.shape[0], img.shape[1]
    cap = cv2.VideoCapture(str(source))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    return h, w


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AeroStream-Vision v2 Unified Runner & MOT Benchmark")
    p.add_argument("--source", type=Path, required=True, help="Görüntü klasörü veya video yolu")
    p.add_argument("--gt", type=Path, default=None, help="VisDrone-MOT GT annotation .txt (HOTA/MOTA/IDF1 için)")
    p.add_argument("--weights", type=Path, required=True, help="YOLO .pt veya TensorRT .engine yolu")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--imgsz", type=int, default=None, help="Detector giriş boyutu (boşsa config'den)")
    p.add_argument("--half", action="store_true", help="CUDA FP16 inference")
    p.add_argument("--output", type=Path, default=Path("runs_v2/eval_single"))
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--max-frames", type=int, default=None)

    p.add_argument("--transport", choices=["v1", "v2"], default="v2")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--grid-rows", type=int, default=None)
    p.add_argument("--grid-cols", type=int, default=None)
    p.add_argument("--jpeg-quality", type=int, default=None)
    p.add_argument("--resize-width", type=int, default=960)
    p.add_argument("--target-fps", type=float, default=30.0)
    p.add_argument("--frame-timeout-ms", type=float, default=60.0)
    p.add_argument("--fec-group-size", type=int, default=None)
    p.add_argument("--no-roi-fec", action="store_true")

    p.add_argument("--loss-mode", choices=["none", "bernoulli", "gilbert_elliott"], default="gilbert_elliott")
    p.add_argument("--loss-rate", type=float, default=0.20)
    p.add_argument("--burst-length", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--concealment",
        choices=["zero", "prev", "mc_prev", "dl", "mc_dl", "v2"],
        default="v2",
    )
    p.add_argument("--concealer-weights", type=Path, default=None)
    p.add_argument("--dl-scale", type=float, default=0.5)
    p.add_argument("--zero-copy", action="store_true", help="GPU tensör doğrudan dedektöre aktarılır (v2)")

    p.add_argument("--tracker", choices=["bytetrack", "loss_aware"], default="loss_aware")
    p.add_argument("--no-reid", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    det_cfg = cfg.get("detection", cfg.get("model", {}))
    trk_cfg = cfg.get("tracking", {})
    tr2_cfg = cfg.get("transport_v2", {})
    c2_cfg = cfg.get("concealer_v2", {})
    t2_cfg = cfg.get("tracker_v2", {})

    args.output.mkdir(parents=True, exist_ok=True)
    orig_h, orig_w = _probe_source_shape(args.source)
    if args.resize_width and orig_w > args.resize_width:
        stream_w = args.resize_width
        stream_h = max(2, int(round(orig_h * (args.resize_width / float(orig_w)))) // 2 * 2)
    else:
        stream_h, stream_w = orig_h, orig_w

    # Transport parameters
    if args.transport == "v2":
        grid_rows = args.grid_rows or int(tr2_cfg.get("grid_rows", 10))
        grid_cols = args.grid_cols or int(tr2_cfg.get("grid_cols", 10))
        jpeg_q = args.jpeg_quality or int(tr2_cfg.get("jpeg_quality", 70))
        interleave = True
        fec_group = int(tr2_cfg.get("fec_group_size", 8)) if args.fec_group_size is None else args.fec_group_size
        strict_mtu = True
        use_roi_fec = (not args.no_roi_fec) and bool(tr2_cfg.get("roi_fec", True))
        max_buf = int(tr2_cfg.get("max_buffered_frames", 3))
    else:
        grid_rows = args.grid_rows or 8
        grid_cols = args.grid_cols or 8
        jpeg_q = args.jpeg_quality or 75
        interleave = False
        fec_group = 0 if args.fec_group_size is None else args.fec_group_size
        strict_mtu = False
        use_roi_fec = False
        max_buf = 1

    # Concealer setup
    gmc = None
    concealer_v1 = None
    concealer_v2 = None
    if args.concealment in {"mc_prev", "mc_dl"}:
        gmc = GlobalMotionCompensator(use_homography=(args.concealment == "mc_dl"))
    if args.concealment in {"dl", "mc_dl"}:
        from src.concealment import DLConcealer

        w_path = args.concealer_weights or Path("runs/phase4_concealer/best_concealer.pt")
        concealer_v1 = DLConcealer(weights_path=w_path, device=args.device, infer_scale=args.dl_scale)
        dummy = np.zeros((stream_h, stream_w, 3), dtype=np.uint8)
        _ = concealer_v1.conceal(dummy, dummy, np.ones((stream_h, stream_w), dtype=np.uint8))
    elif args.concealment == "v2":
        from src.concealment import DLConcealerV2

        w_path = args.concealer_weights or Path(c2_cfg.get("weights", "runs_v2/concealer_v2/best_concealer_v2.pt"))
        concealer_v2 = DLConcealerV2(
            weights_path=w_path,
            device=args.device,
            infer_scale=args.dl_scale,
            use_homography=bool(c2_cfg.get("use_homography", True)),
        )
        dummy = np.zeros((stream_h, stream_w, 3), dtype=np.uint8)
        _ = concealer_v2.step(dummy, np.ones((stream_h, stream_w), dtype=np.uint8))
        concealer_v2.reset()

    # Detector setup
    imgsz = args.imgsz or int(det_cfg.get("imgsz", 960))
    detector = UAVDetector(
        weights=str(args.weights),
        device=args.device,
        imgsz=imgsz,
        conf_threshold=float(det_cfg.get("conf_threshold", 0.25)),
        iou_threshold=float(det_cfg.get("iou_threshold", 0.45)),
        half=args.half,
    )
    detector.warmup()

    # Tracker setup
    if args.tracker == "loss_aware":
        tracker = LossAwareUAVTracker(
            track_activation_threshold=float(t2_cfg.get("track_activation_threshold", 0.35)),
            ghost_activation_threshold=float(t2_cfg.get("ghost_activation_threshold", 0.60)),
            low_conf_threshold=float(t2_cfg.get("low_conf_threshold", 0.10)),
            lost_track_buffer=int(t2_cfg.get("lost_track_buffer", 45)),
            iou_threshold=float(t2_cfg.get("iou_threshold", 0.25)),
            low_iou_threshold=float(t2_cfg.get("low_iou_threshold", 0.45)),
            mask_freeze_ratio=float(t2_cfg.get("mask_freeze_ratio", 0.45)),
            mask_ghost_ratio=float(t2_cfg.get("mask_ghost_ratio", 0.30)),
            max_frozen_frames=int(t2_cfg.get("max_frozen_frames", 15)),
            use_reid=(not args.no_reid) and bool(t2_cfg.get("use_reid", True)),
            reid_weight=float(t2_cfg.get("reid_weight", 0.20)),
            frame_rate=int(t2_cfg.get("frame_rate", 30)),
            trail_length=int(t2_cfg.get("trail_length", 20)),
        )
    else:
        tracker = UAVTracker(
            track_activation_threshold=float(trk_cfg.get("track_activation_threshold", 0.35)),
            lost_track_buffer=int(trk_cfg.get("lost_track_buffer", 45)),
            minimum_matching_threshold=float(trk_cfg.get("minimum_matching_threshold", 0.88)),
            frame_rate=int(trk_cfg.get("frame_rate", 30)),
            trail_length=int(trk_cfg.get("trail_length", 20)),
        )

    packetizer = TilePacketizer(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        jpeg_quality=jpeg_q,
        min_quality=int(tr2_cfg.get("min_quality", 30)) if args.transport == "v2" else 35,
        resize_width=args.resize_width,
        interleave=interleave,
        fec_group_size=fec_group,
        strict_mtu=strict_mtu,
    )
    channel_cfg = ChannelConfig(
        mode=args.loss_mode,
        loss_rate=args.loss_rate,
        burst_length=args.burst_length,
        seed=args.seed,
    )
    rx_conceal = "zero" if args.concealment in {"mc_prev", "dl", "mc_dl", "v2"} else args.concealment
    receiver = UDPVideoReceiver(
        host="127.0.0.1",
        port=args.port,
        frame_timeout_ms=args.frame_timeout_ms,
        concealment=rx_conceal,
        interleave=interleave,
        fec_group_size=fec_group,
        max_buffered_frames=max_buf,
    )
    sender = UDPVideoSender(
        host="127.0.0.1",
        port=args.port,
        packetizer=packetizer,
        channel_config=channel_cfg,
        target_fps=args.target_fps,
    )

    roi_lock = threading.Lock()
    shared_roi_boxes: list[tuple[float, float, float, float]] = []

    def sender_loop() -> None:
        try:
            for idx, frame in iter_source_frames(args.source):
                if args.max_frames is not None and idx >= args.max_frames:
                    break
                boxes = None
                if use_roi_fec:
                    with roi_lock:
                        boxes = list(shared_roi_boxes) if shared_roi_boxes else None
                sender.send_frame(frame, frame_id=idx, roi_boxes=boxes)
            sender.send_eos()
        finally:
            sender.close()

    t_sender = threading.Thread(target=sender_loop, daemon=True)
    t_sender.start()

    writer = None
    prev_frame: np.ndarray | None = None
    mot_rows: list[tuple[int, int, float, float, float, float, float, int]] = []
    lifespans: dict[int, int] = defaultdict(int)
    total_dets = 0
    tile_losses: list[float] = []
    latencies_ms: list[float] = []
    conceal_ms: list[float] = []
    infer_ms: list[float] = []

    t_start = time.perf_counter()
    try:
        while True:
            event = receiver.next_frame()
            if event is None:
                break
            rec = event.frame
            tile_losses.append(rec.tile_loss_rate)
            latencies_ms.append(event.latency_ms)

            frame_img = rec.image
            H_mat: np.ndarray | None = None
            gpu_tensor = None

            tc0 = time.perf_counter()
            if args.concealment == "v2":
                frame_img, H_mat, gpu_tensor = concealer_v2.step(
                    rec.image, rec.loss_mask, return_tensor=args.zero_copy
                )
                conceal_ms.append((time.perf_counter() - tc0) * 1000.0)
            elif args.concealment == "mc_prev":
                if prev_frame is not None:
                    H_mat = gmc.estimate_homography(rec.image, prev_frame, rec.loss_mask)
                frame_img = gmc.conceal(rec.image, prev_frame, rec.loss_mask)
                conceal_ms.append((time.perf_counter() - tc0) * 1000.0)
                prev_frame = frame_img
            elif args.concealment == "dl":
                frame_img = concealer_v1.conceal(rec.image, prev_frame, rec.loss_mask)
                conceal_ms.append((time.perf_counter() - tc0) * 1000.0)
                prev_frame = frame_img
            elif args.concealment == "mc_dl":
                if prev_frame is not None:
                    H_mat = gmc.estimate_homography(rec.image, prev_frame, rec.loss_mask)
                aligned_prev = gmc.warp_with_matrix(prev_frame, H_mat) if prev_frame is not None else None
                frame_img = concealer_v1.conceal(rec.image, aligned_prev, rec.loss_mask)
                conceal_ms.append((time.perf_counter() - tc0) * 1000.0)
                prev_frame = frame_img
            else:
                conceal_ms.append(0.0)

            if gpu_tensor is not None:
                res = detector.predict_tensor(gpu_tensor, (frame_img.shape[0], frame_img.shape[1]), frame_id=rec.frame_id)
            else:
                res = detector.predict(frame_img, frame_id=rec.frame_id)
            infer_ms.append(res.inference_ms)

            if args.tracker == "loss_aware":
                res = tracker.update(res, homography=H_mat, loss_mask=rec.loss_mask, frame=frame_img)
                if use_roi_fec:
                    with roi_lock:
                        shared_roi_boxes = tracker.get_active_boxes()
            else:
                res = tracker.update(res)

            total_dets += len(res.detections)
            fid_1idx = rec.frame_id + 1
            for d in res.detections:
                if d.track_id is not None:
                    lifespans[d.track_id] += 1
                    mot_rows.append((fid_1idx, d.track_id, d.x1, d.y1, d.x2, d.y2, d.confidence, d.class_id))

            if not args.no_video:
                vis = UAVDetector.draw(frame_img, res, trails=tracker.trails)
                hud = (
                    f"{args.transport.upper()} | {args.loss_mode} {args.loss_rate*100:.0f}% | "
                    f"TileLoss:{rec.tile_loss_rate*100:.1f}% (FEC:{rec.recovered_tiles}) | "
                    f"{args.concealment}+{args.tracker}"
                )
                cv2.putText(
                    vis, hud, (12, vis.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2, cv2.LINE_AA,
                )
                if writer is None:
                    hh, ww = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(args.output / "out.mp4"), fourcc, 30.0, (ww, hh))
                writer.write(vis)
    finally:
        t_sender.join(timeout=5.0)
        receiver.close()
        if writer is not None:
            writer.release()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    n_frames = len(tile_losses)
    life_vals = list(lifespans.values())

    pred_txt = args.output / "mot_preds.txt"
    write_mot_predictions(pred_txt, mot_rows)

    mot_metrics = None
    if args.gt is not None and args.gt.exists():
        sx = stream_w / float(orig_w)
        sy = stream_h / float(orig_h)
        mot_metrics = evaluate_sequence(args.gt, pred_txt, scale_x=sx, scale_y=sy)

    report = {
        "source": str(args.source),
        "transport": args.transport,
        "concealment": args.concealment,
        "tracker": args.tracker,
        "grid": f"{grid_rows}x{grid_cols}",
        "interleave": interleave,
        "fec_group_size": fec_group,
        "roi_fec": use_roi_fec,
        "loss_mode": args.loss_mode,
        "target_loss_rate": args.loss_rate,
        "burst_length": args.burst_length,
        "frames_sent": sender.frames_sent,
        "frames_received": n_frames,
        "packets_sent": sender.channel.sent_packets,
        "packets_dropped_sim": sender.channel.dropped_packets,
        "observed_channel_loss_rate": round(sender.channel.observed_loss_rate, 4),
        "packets_recovered_fec": receiver.packets_recovered_fec,
        "max_datagram_bytes": sender.max_datagram_bytes,
        "avg_tile_loss_rate": round(sum(tile_losses) / max(n_frames, 1), 4),
        "avg_udp_latency_ms": round(sum(latencies_ms) / max(n_frames, 1), 2),
        "avg_conceal_ms": round(sum(conceal_ms) / max(n_frames, 1), 2),
        "avg_inference_ms": round(sum(infer_ms) / max(n_frames, 1), 2),
        "avg_fps": round(n_frames / elapsed, 2),
        "avg_detections_per_frame": round(total_dets / max(n_frames, 1), 2),
        "unique_track_ids": len(life_vals),
        "avg_track_lifespan_frames": round(sum(life_vals) / max(len(life_vals), 1), 2),
        "frozen_events": getattr(tracker, "frozen_events", 0),
        "suppressed_ghosts": getattr(tracker, "suppressed_ghosts", 0),
        "mot_metrics": mot_metrics,
    }

    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
