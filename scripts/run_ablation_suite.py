from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AeroStream-Vision v1 vs v2 Full Ablation Benchmark Suite")
    p.add_argument("--source", type=Path, required=True, help="VisDrone-MOT sequence directory")
    p.add_argument("--gt", type=Path, required=True, help="Matching VisDrone-MOT annotation .txt")
    p.add_argument("--v1-weights", type=Path, required=True, help="Baseline YOLO11n best.pt")
    p.add_argument("--v2-weights", type=Path, required=True, help="AeroStream v2 YOLO11-P2 best.pt")
    p.add_argument("--concealer-v2-weights", type=Path, required=True, help="GatedNAFConcealer v2 .pt")
    p.add_argument("--output", type=Path, default=Path("runs_v2/benchmark"))
    p.add_argument("--loss-rates", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20, 0.30])
    p.add_argument("--burst-length", type=float, default=4.0)
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--base-port", type=int, default=5100)
    return p.parse_args()


def _format_markdown(rows: list[dict]) -> str:
    hdr = (
        "| Config | Loss | TileLoss | FEC Rec | MaxPkt | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FPS | Conceal ms | Infer ms |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = []
    for r in rows:
        m = r.get("mot_metrics") or {}
        lines.append(
            f"| `{r['config_name']}` "
            f"| {r['target_loss_rate']*100:.0f}% "
            f"| {r['avg_tile_loss_rate']*100:.1f}% "
            f"| {r['packets_recovered_fec']} "
            f"| {r['max_datagram_bytes']} B "
            f"| {m.get('HOTA', 0)*100:.2f} "
            f"| {m.get('DetA', 0)*100:.2f} "
            f"| {m.get('AssA', 0)*100:.2f} "
            f"| {m.get('MOTA', 0)*100:.2f} "
            f"| {m.get('IDF1', 0)*100:.2f} "
            f"| {m.get('IDSW', 0)} "
            f"| {r['avg_fps']:.1f} "
            f"| {r['avg_conceal_ms']:.1f} "
            f"| {r['avg_inference_ms']:.1f} |"
        )
    return hdr + "\n" + "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    configs = [
        {
            "name": "v1_zero_bt",
            "transport": "v1",
            "concealment": "zero",
            "tracker": "bytetrack",
            "weights": args.v1_weights,
            "extra": ["--imgsz", "960"],
        },
        {
            "name": "v1_prev_bt",
            "transport": "v1",
            "concealment": "prev",
            "tracker": "bytetrack",
            "weights": args.v1_weights,
            "extra": ["--imgsz", "960"],
        },
        {
            "name": "v1_mc_prev_bt",
            "transport": "v1",
            "concealment": "mc_prev",
            "tracker": "bytetrack",
            "weights": args.v1_weights,
            "extra": ["--imgsz", "960"],
        },
        {
            "name": "v2_full",
            "transport": "v2",
            "concealment": "v2",
            "tracker": "loss_aware",
            "weights": args.v2_weights,
            "extra": [
                "--imgsz", "1024",
                "--half",
                "--zero-copy",
                "--concealer-weights", str(args.concealer_v2_weights),
            ],
        },
    ]

    all_rows: list[dict] = []
    port = args.base_port
    for lr in args.loss_rates:
        loss_mode = "none" if lr <= 0.0 else "gilbert_elliott"
        for cfg in configs:
            run_dir = args.output / f"{args.source.name}_{cfg['name']}_{int(round(lr*100))}pct"
            cmd = [
                sys.executable, "-m", "scripts.run_aerostream_v2",
                "--source", str(args.source),
                "--gt", str(args.gt),
                "--weights", str(cfg["weights"]),
                "--device", args.device,
                "--output", str(run_dir),
                "--no-video",
                "--max-frames", str(args.max_frames),
                "--transport", cfg["transport"],
                "--concealment", cfg["concealment"],
                "--tracker", cfg["tracker"],
                "--loss-mode", loss_mode,
                "--loss-rate", str(lr),
                "--burst-length", str(args.burst_length),
                "--port", str(port),
                *cfg["extra"],
            ]
            port += 1
            print(f"\n>>> Çalıştırılıyor: {cfg['name']} @ {lr*100:.0f}% ({loss_mode})")
            subprocess.run(cmd, check=True)
            rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            rep["config_name"] = cfg["name"]
            all_rows.append(rep)

    md = f"# AeroStream-Vision v1 vs v2 Benchmark ({args.source.name})\n\n" + _format_markdown(all_rows) + "\n"
    (args.output / "benchmark_summary.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (args.output / "benchmark_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
