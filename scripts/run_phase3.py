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

from src.tracking.tracker import UAVTracker
from src.transport import (
    ChannelConfig,
    TilePacketizer,
    UDPVideoReceiver,
    UDPVideoSender,
)
from src.vision.detector import UAVDetector


def iter_source_frames(source: Path):
    """Klasördeki sıralı .jpg/.png karelerini veya video dosyasını okur."""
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Faz 3/4: UDP Akışı + Paket Kaybı Altında MOT ve Onarım")
    p.add_argument("--source", type=Path, required=True, help="Görüntü klasörü veya video yolu")
    p.add_argument("--weights", type=Path, default=Path("weights/best.pt"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output", type=Path, default=Path("runs/phase3"))
    p.add_argument("--no-video", action="store_true")

    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--grid-rows", type=int, default=8)
    p.add_argument("--grid-cols", type=int, default=8)
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--resize-width", type=int, default=960)
    p.add_argument("--target-fps", type=float, default=30.0)
    p.add_argument("--frame-timeout-ms", type=float, default=60.0)
    p.add_argument("--loss-mode", choices=["none", "bernoulli", "gilbert_elliott"], default="none")
    p.add_argument("--loss-rate", type=float, default=0.0)
    p.add_argument("--burst-length", type=float, default=4.0)
    p.add_argument(
        "--concealment",
        choices=["zero", "prev", "mc_prev", "dl", "mc_dl"],
        default="zero",
    )
    p.add_argument(
        "--concealer-weights",
        type=Path,
        default=Path("runs/phase4_concealer/best_concealer.pt"),
    )
    p.add_argument(
        "--dl-scale",
        type=float,
        default=0.5,
        help="DLConcealer çıkarım ölçeği (0.5 = yarı çözünürlük, 4x daha hızlı)",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    det_cfg = cfg.get("detection", cfg.get("model", {}))
    trk_cfg = cfg.get("tracking", {})

    args.output.mkdir(parents=True, exist_ok=True)

    gmc = None
    if args.concealment in {"mc_prev", "mc_dl"}:
        from src.concealment import GlobalMotionCompensator

        gmc = GlobalMotionCompensator()

    concealer = None
    if args.concealment in {"dl", "mc_dl"}:
        if not args.concealer_weights.exists():
            raise FileNotFoundError(f"Concealer ağırlığı bulunamadı: {args.concealer_weights}")
        from src.concealment import DLConcealer

        concealer = DLConcealer(
            weights_path=args.concealer_weights,
            device=args.device,
            infer_scale=args.dl_scale,
        )
        dummy_img = np.zeros((540, args.resize_width, 3), dtype=np.uint8)
        dummy_mask = np.ones((540, args.resize_width), dtype=np.uint8)
        _ = concealer.conceal(dummy_img, dummy_img, dummy_mask)

    detector = UAVDetector(
        weights=str(args.weights),
        device=args.device,
        imgsz=det_cfg.get("imgsz", 960),
        conf_threshold=det_cfg.get("conf_threshold", 0.25),
        iou_threshold=det_cfg.get("iou_threshold", 0.45),
    )
    detector.warmup()

    tracker = UAVTracker(
        track_activation_threshold=trk_cfg.get("track_activation_threshold", 0.35),
        lost_track_buffer=trk_cfg.get("lost_track_buffer", 45),
        minimum_matching_threshold=trk_cfg.get("minimum_matching_threshold", 0.88),
        frame_rate=trk_cfg.get("frame_rate", 30),
        trail_length=trk_cfg.get("trail_length", 20),
    )

    packetizer = TilePacketizer(
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        jpeg_quality=args.jpeg_quality,
        resize_width=args.resize_width,
    )
    channel_cfg = ChannelConfig(
        mode=args.loss_mode,
        loss_rate=args.loss_rate,
        burst_length=args.burst_length,
        seed=args.seed,
    )

    receiver_concealment = "zero" if args.concealment in {"mc_prev", "dl", "mc_dl"} else args.concealment
    receiver = UDPVideoReceiver(
        host="127.0.0.1",
        port=args.port,
        frame_timeout_ms=args.frame_timeout_ms,
        concealment=receiver_concealment,
    )
    sender = UDPVideoSender(
        host="127.0.0.1",
        port=args.port,
        packetizer=packetizer,
        channel_config=channel_cfg,
        target_fps=args.target_fps,
    )

    def sender_loop() -> None:
        try:
            for idx, frame in iter_source_frames(args.source):
                sender.send_frame(frame, frame_id=idx)
            sender.send_eos()
        finally:
            sender.close()

    t_sender = threading.Thread(target=sender_loop, daemon=True)
    t_sender.start()

    writer = None
    prev_frame: np.ndarray | None = None
    lifespans: dict[int, int] = defaultdict(int)
    total_dets = 0
    tile_losses: list[float] = []
    latencies_ms: list[float] = []
    conceal_times_ms: list[float] = []
    infer_times_ms: list[float] = []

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
            if args.concealment == "mc_prev":
                tc0 = time.perf_counter()
                frame_img = gmc.conceal(rec.image, prev_frame, rec.loss_mask)
                conceal_times_ms.append((time.perf_counter() - tc0) * 1000.0)
                prev_frame = frame_img
            elif args.concealment == "dl":
                tc0 = time.perf_counter()
                frame_img = concealer.conceal(rec.image, prev_frame, rec.loss_mask)
                conceal_times_ms.append((time.perf_counter() - tc0) * 1000.0)
                prev_frame = frame_img
            elif args.concealment == "mc_dl":
                tc0 = time.perf_counter()
                aligned_prev = gmc.warp_prev(rec.image, prev_frame, rec.loss_mask)
                frame_img = concealer.conceal(rec.image, aligned_prev, rec.loss_mask)
                conceal_times_ms.append((time.perf_counter() - tc0) * 1000.0)
                prev_frame = frame_img
            else:
                conceal_times_ms.append(0.0)

            res = detector.predict(frame_img, frame_id=rec.frame_id)
            infer_times_ms.append(res.inference_ms)
            res = tracker.update(res)

            total_dets += len(res.detections)
            for d in res.detections:
                if d.track_id is not None:
                    lifespans[d.track_id] += 1

            if not args.no_video:
                vis = UAVDetector.draw(frame_img, res, trails=tracker.trails)
                hud = (
                    f"UDP {args.loss_mode} ({args.loss_rate*100:.0f}%) | "
                    f"TileLoss: {rec.tile_loss_rate*100:.1f}% | "
                    f"Conceal: {args.concealment} | Lat: {event.latency_ms:.1f}ms"
                )
                cv2.putText(
                    vis, hud, (12, vis.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA,
                )
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(args.output / "phase3_out.mp4"), fourcc, 30.0, (w, h))
                writer.write(vis)
    finally:
        t_sender.join(timeout=5.0)
        receiver.close()
        if writer is not None:
            writer.release()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    n_frames = len(tile_losses)
    life_vals = list(lifespans.values())

    report = {
        "source": str(args.source),
        "loss_mode": args.loss_mode,
        "target_loss_rate": args.loss_rate,
        "burst_length": args.burst_length,
        "concealment": args.concealment,
        "dl_scale": args.dl_scale if args.concealment in {"dl", "mc_dl"} else None,
        "grid": f"{args.grid_rows}x{args.grid_cols}",
        "frames_sent": sender.frames_sent,
        "frames_received": n_frames,
        "packets_sent": sender.channel.sent_packets,
        "packets_dropped_sim": sender.channel.dropped_packets,
        "observed_channel_loss_rate": round(sender.channel.observed_loss_rate, 4),
        "packets_received": receiver.packets_received,
        "max_datagram_bytes": sender.max_datagram_bytes,
        "avg_tile_loss_rate": round(sum(tile_losses) / max(n_frames, 1), 4),
        "avg_udp_latency_ms": round(sum(latencies_ms) / max(n_frames, 1), 2),
        "avg_conceal_ms": round(sum(conceal_times_ms) / max(n_frames, 1), 2),
        "avg_inference_ms": round(sum(infer_times_ms) / max(n_frames, 1), 2),
        "avg_fps": round(n_frames / elapsed, 2),
        "avg_detections_per_frame": round(total_dets / max(n_frames, 1), 2),
        "unique_track_ids": len(life_vals),
        "avg_track_lifespan_frames": round(sum(life_vals) / max(len(life_vals), 1), 2),
        "max_track_lifespan_frames": max(life_vals, default=0),
    }

    report_path = args.output / "phase3_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()