from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.transport.channel import ChannelConfig, LossChannel
from src.transport.packetizer import interleave_order, tile_bounds


def _make_drive_sync_callback(drive_dir: Path | None, every_n: int = 2):
    if drive_dir is None:
        return None
    drive_dir.mkdir(parents=True, exist_ok=True)
    best_fitness = {"val": -1.0}

    def _on_fit_epoch_end(trainer) -> None:
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        save_dir = Path(trainer.save_dir)
        weights_dir = save_dir / "weights"
        is_new_best = False
        cur_fit = float(getattr(trainer, "fitness", 0.0) or 0.0)
        if cur_fit > best_fitness["val"]:
            best_fitness["val"] = cur_fit
            is_new_best = True

        if not is_new_best and (epoch % max(1, every_n) != 0):
            return

        dst_weights = drive_dir / "weights"
        dst_weights.mkdir(parents=True, exist_ok=True)
        for fname in ("last.pt", "best.pt"):
            src = weights_dir / fname
            if src.exists():
                shutil.copy2(src, dst_weights / fname)
        for meta in ("results.csv", "args.yaml"):
            src = save_dir / meta
            if src.exists():
                shutil.copy2(src, drive_dir / meta)

    return _on_fit_epoch_end


def _degrade_image_and_labels(
    img: np.ndarray,
    labels: list[str],
    rng: random.Random,
    grid_rows: int = 10,
    grid_cols: int = 10,
) -> tuple[np.ndarray, list[str]]:
    """
    Simulates real AeroStream UDP transport degradation for Loss-Aware fine-tuning:
      1) JPEG compression jitter (Q=45..80)
      2) Interleaved (80%) or raster (20%) Gilbert-Elliott burst tile loss (5%..30%)
      3) Fill mix: shifted/blurred neighbor (simulating concealment artifact), gray mean, or black fill
    Filters GT boxes >85% occluded ONLY for hard black-fill samples.
    """
    h, w = img.shape[:2]
    out = img.copy()

    # 1. JPEG compression jitter
    q = rng.randint(45, 80)
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if dec is not None:
            out = dec

    # 2. Sample tile loss mask
    loss_rate = rng.uniform(0.05, 0.30)
    burst = rng.uniform(2.0, 6.0)
    ch = LossChannel(ChannelConfig(mode="gilbert_elliott", loss_rate=loss_rate, burst_length=burst, seed=rng.randint(0, 10**9)))
    order = interleave_order(grid_rows, grid_cols) if rng.random() < 0.80 else list(range(grid_rows * grid_cols))

    mask = np.zeros((h, w), dtype=np.uint8)
    for tid in order:
        if ch.should_drop():
            y1, y2, x1, x2 = tile_bounds(h, w, grid_rows, grid_cols, tid)
            mask[y1:y2, x1:x2] = 255

    fill_mode = rng.choices(["concealed_sim", "black", "gray"], weights=[0.60, 0.25, 0.15], k=1)[0]
    if fill_mode == "concealed_sim":
        # Simulate slight camera shift + mild blur (realistic GMC+U-Net residual error)
        dx = rng.uniform(-6.0, 6.0)
        dy = rng.uniform(-6.0, 6.0)
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        shifted = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        k = rng.choice([3, 5])
        blurred = cv2.GaussianBlur(shifted, (k, k), 0)
        out[mask > 0] = blurred[mask > 0]
    elif fill_mode == "gray":
        mean_val = out.mean(axis=(0, 1)).astype(np.uint8)
        out[mask > 0] = mean_val
    else:
        out[mask > 0] = 0

    if fill_mode != "black":
        return out, labels

    # Filter boxes heavily erased by pure black fill
    kept: list[str] = []
    for line in labels:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0, int((xc - bw / 2.0) * w))
        y1 = max(0, int((yc - bh / 2.0) * h))
        x2 = min(w, int((xc + bw / 2.0) * w))
        y2 = min(h, int((yc + bh / 2.0) * h))
        if x2 <= x1 or y2 <= y1:
            continue
        occ = float((mask[y1:y2, x1:x2] > 0).mean())
        if occ < 0.85:
            kept.append(line)
    return out, kept


def prepare_loss_aware_dataset(
    base_yaml: Path,
    out_root: Path,
    degraded_ratio: float = 0.60,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    yaml_out = out_root / "visdrone_loss_aware.yaml"
    if yaml_out.exists() and not overwrite:
        print(f"Loss-aware dataset zaten hazır: {yaml_out}")
        return yaml_out

    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    base_path = Path(cfg["path"])
    train_imgs_dir = base_path / cfg["train"]
    val_imgs_dir = base_path / cfg["val"]
    train_lbls_dir = base_path / str(cfg["train"]).replace("images/", "labels/")

    out_train_img = out_root / "images" / "train"
    out_train_lbl = out_root / "labels" / "train"
    out_train_img.mkdir(parents=True, exist_ok=True)
    out_train_lbl.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    img_paths = sorted(p for p in train_imgs_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Loss-aware dataset hazırlanıyor: {len(img_paths)} train görsel (degraded={degraded_ratio:.0%})...")

    for p in tqdm(img_paths, desc="Loss-Aware Aug"):
        lbl_src = train_lbls_dir / f"{p.stem}.txt"
        lbl_dst = out_train_lbl / f"{p.stem}.txt"
        img_dst = out_train_img / p.name

        labels = lbl_src.read_text(encoding="utf-8").splitlines() if lbl_src.exists() else []
        if rng.random() < degraded_ratio:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            deg_img, kept_labels = _degrade_image_and_labels(img, labels, rng)
            cv2.imwrite(str(img_dst), deg_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            lbl_dst.write_text("\n".join(kept_labels) + ("\n" if kept_labels else ""), encoding="utf-8")
        else:
            if not img_dst.exists():
                try:
                    os.symlink(p.resolve(), img_dst)
                except OSError:
                    shutil.copy2(p, img_dst)
            if not lbl_dst.exists() and lbl_src.exists():
                shutil.copy2(lbl_src, lbl_dst)

    new_cfg = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": str(val_imgs_dir.resolve()),
        "names": cfg["names"],
    }
    yaml_out.write_text(yaml.safe_dump(new_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Loss-aware YAML hazır: {yaml_out}")
    return yaml_out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AeroStream v2: 2-Stage YOLO11-P2 A100 Trainer")
    p.add_argument("--stage", choices=["clean", "loss_aware", "both"], default="both")
    p.add_argument("--data", type=Path, required=True, help="VisDrone DET YAML yolu")
    p.add_argument("--model-yaml", type=Path, default=Path("configs/yolo11m-p2.yaml"))
    p.add_argument("--pretrained", type=str, default="yolo11m.pt", help="Transfer öğrenme ağırlığı")
    p.add_argument("--clean-weights", type=Path, default=None, help="Stage 2B için Stage 2A best.pt")
    p.add_argument("--project", type=Path, default=Path("runs_v2"))
    p.add_argument("--drive-dir", type=Path, default=None, help="Colab Drive otomatik yedek klasörü")
    p.add_argument("--sync-every", type=int, default=2, help="Drive'a kaç epoch'ta bir yedek alınacağı")

    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=100, help="Stage 2A (clean) epoch")
    p.add_argument("--la-epochs", type=int, default=25, help="Stage 2B (loss_aware) epoch")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--cache", type=str, default="", help="'ram', 'disk' veya boş")
    p.add_argument("--resume", action="store_true", help="Drive/local last.pt varsa kaldığı yerden devam et")
    p.add_argument("--la-data-dir", type=Path, default=Path("/content/data/visdrone_loss_aware"))
    p.add_argument("--la-ratio", type=float, default=0.60)
    p.add_argument("--export-onnx", action="store_true")
    p.add_argument("--export-trt", action="store_true")
    return p.parse_args()


def _run_clean_stage(args: argparse.Namespace) -> Path:
    from ultralytics import YOLO

    run_name = "detector_p2_clean"
    local_dir = args.project / run_name
    drive_sub = (args.drive_dir / run_name) if args.drive_dir else None
    cb = _make_drive_sync_callback(drive_sub, every_n=args.sync_every)

    resume_ckpt = None
    if args.resume:
        for cand in [local_dir / "weights" / "last.pt", (drive_sub / "weights" / "last.pt") if drive_sub else None]:
            if cand is not None and cand.exists():
                resume_ckpt = cand
                break

    if resume_ckpt is not None:
        print(f"[Stage 2A] Resume ediliyor: {resume_ckpt}")
        model = YOLO(str(resume_ckpt))
        if cb is not None:
            model.add_callback("on_fit_epoch_end", cb)
        model.train(resume=True)
    else:
        print(f"[Stage 2A] Başlıyor | YAML={args.model_yaml} | Pretrained={args.pretrained} | imgsz={args.imgsz} | batch={args.batch}")
        model = YOLO(str(args.model_yaml))
        if args.pretrained:
            model = model.load(args.pretrained)
        if cb is not None:
            model.add_callback("on_fit_epoch_end", cb)
        cache_val = args.cache if args.cache in {"ram", "disk"} else False
        model.train(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=str(args.project),
            name=run_name,
            exist_ok=True,
            amp=True,
            cache=cache_val,
            cos_lr=True,
            lr0=0.01,
            lrf=0.01,
            warmup_epochs=3.0,
            mosaic=1.0,
            close_mosaic=15,
            copy_paste=0.15,
            scale=0.6,
            mixup=0.05,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            patience=30,
            seed=42,
        )

    best_pt = local_dir / "weights" / "best.pt"
    if drive_sub is not None and best_pt.exists():
        (drive_sub / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, drive_sub / "weights" / "best.pt")
    return best_pt


def _run_loss_aware_stage(args: argparse.Namespace, clean_best: Path) -> Path:
    from ultralytics import YOLO

    la_yaml = prepare_loss_aware_dataset(
        base_yaml=args.data,
        out_root=args.la_data_dir,
        degraded_ratio=args.la_ratio,
        seed=42,
    )

    run_name = "detector_p2_loss_aware"
    local_dir = args.project / run_name
    drive_sub = (args.drive_dir / run_name) if args.drive_dir else None
    cb = _make_drive_sync_callback(drive_sub, every_n=args.sync_every)

    resume_ckpt = None
    if args.resume:
        for cand in [local_dir / "weights" / "last.pt", (drive_sub / "weights" / "last.pt") if drive_sub else None]:
            if cand is not None and cand.exists():
                resume_ckpt = cand
                break

    if resume_ckpt is not None:
        print(f"[Stage 2B] Resume ediliyor: {resume_ckpt}")
        model = YOLO(str(resume_ckpt))
        if cb is not None:
            model.add_callback("on_fit_epoch_end", cb)
        model.train(resume=True)
    else:
        print(f"[Stage 2B] Loss-Aware Fine-Tuning | Base={clean_best} | epochs={args.la_epochs}")
        model = YOLO(str(clean_best))
        if cb is not None:
            model.add_callback("on_fit_epoch_end", cb)
        model.train(
            data=str(la_yaml),
            epochs=args.la_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=str(args.project),
            name=run_name,
            exist_ok=True,
            amp=True,
            cos_lr=True,
            lr0=0.001,
            lrf=0.05,
            warmup_epochs=1.5,
            mosaic=0.6,
            close_mosaic=5,
            copy_paste=0.10,
            scale=0.5,
            fliplr=0.5,
            seed=42,
        )

    best_pt = local_dir / "weights" / "best.pt"
    if drive_sub is not None and best_pt.exists():
        (drive_sub / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, drive_sub / "weights" / "best.pt")
    return best_pt


def main() -> None:
    args = parse_args()
    final_best = args.clean_weights

    if args.stage in {"clean", "both"}:
        final_best = _run_clean_stage(args)

    if args.stage in {"loss_aware", "both"}:
        if final_best is None or not Path(final_best).exists():
            # Fallback to Drive copy if available
            if args.drive_dir is not None:
                cand = args.drive_dir / "detector_p2_clean" / "weights" / "best.pt"
                if cand.exists():
                    final_best = cand
        if final_best is None or not Path(final_best).exists():
            raise FileNotFoundError("Stage 2B için geçerli bir Stage 2A best.pt ağırlığı bulunamadı.")
        final_best = _run_loss_aware_stage(args, Path(final_best))

    if final_best is not None and Path(final_best).exists():
        from ultralytics import YOLO

        if args.export_onnx:
            YOLO(str(final_best)).export(format="onnx", imgsz=args.imgsz, half=True, simplify=True)
        if args.export_trt:
            YOLO(str(final_best)).export(format="engine", imgsz=args.imgsz, half=True, simplify=True)


if __name__ == "__main__":
    main()
