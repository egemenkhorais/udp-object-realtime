from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader

from src.concealment.dataset_v2 import VisDroneConcealmentDatasetV2
from src.concealment.losses import ssim_value
from src.concealment.model_v2 import GatedNAFConcealer
from src.concealment.perceptual import DetectionGuidedConcealmentLoss


def _worker_init_fn(_worker_id: int) -> None:
    cv2.setNumThreads(1)


def masked_psnr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    mask_3 = mask.expand_as(pred)
    mse = (((pred - target) ** 2) * mask_3).sum() / (mask_3.sum() + 1e-8)
    mse_val = float(mse.item())
    if mse_val <= 1e-10:
        return 60.0
    return 10.0 * math.log10(1.0 / mse_val)


def evaluate(
    model: GatedNAFConcealer,
    loader: DataLoader,
    criterion: DetectionGuidedConcealmentLoss,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    totals = {
        "val_loss": 0.0,
        "val_l1": 0.0,
        "val_feat": 0.0,
        "val_edge": 0.0,
        "val_masked_psnr": 0.0,
        "val_ssim": 0.0,
        "mc_prev_psnr": 0.0,
        "mc_prev_ssim": 0.0,
    }
    n_batches = 0

    with torch.inference_mode():
        for inp, target, mask in loader:
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(inp)
                loss, parts = criterion(pred, target, mask)

            mc_prev = inp[:, 0:3] * (1.0 - mask) + inp[:, 3:6] * mask

            totals["val_loss"] += float(loss.item())
            totals["val_l1"] += parts["l1"]
            totals["val_feat"] += parts["feat"]
            totals["val_edge"] += parts["edge"]
            totals["val_masked_psnr"] += masked_psnr(pred.float(), target.float(), mask.float())
            totals["val_ssim"] += float(ssim_value(pred.float(), target.float()).item())
            totals["mc_prev_psnr"] += masked_psnr(mc_prev.float(), target.float(), mask.float())
            totals["mc_prev_ssim"] += float(ssim_value(mc_prev.float(), target.float()).item())
            n_batches += 1

    denom = max(n_batches, 1)
    return {k: v / denom for k, v in totals.items()}


def _sync_to_drive(out_dir: Path, drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("best_concealer_v2.pt", "last_concealer_v2.pt", "history_v2.json"):
        src = out_dir / fname
        if src.exists():
            shutil.copy2(src, drive_dir / fname)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AeroStream v2: Detection-Guided GatedNAFConcealer Trainer")
    p.add_argument("--train-seqs", type=Path, required=True)
    p.add_argument("--val-seqs", type=Path, required=True)
    p.add_argument("--gmc-train-cache", type=Path, default=None)
    p.add_argument("--gmc-val-cache", type=Path, default=None)
    p.add_argument("--yolo-weights", type=Path, default=None, help="Frozen YOLO teacher for perceptual loss")
    p.add_argument("--output", type=Path, default=Path("runs_v2/concealer_v2"))
    p.add_argument("--drive-dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--resize-width", type=int, default=960)
    p.add_argument("--crop-size", type=int, default=384)
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--frame-stride", type=int, default=2)
    p.add_argument("--max-triplets-per-seq", type=int, default=250)
    p.add_argument("--feat-weight", type=float, default=0.25)
    p.add_argument("--edge-weight", type=float, default=0.15)
    p.add_argument("--ssim-weight", type=float, default=0.20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bf16", action="store_true", help="A100/Ampere için BF16 zorla (otomatik algılanır)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and (args.bf16 or torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    train_ds = VisDroneConcealmentDatasetV2(
        sequences_root=args.train_seqs,
        gmc_cache_dir=args.gmc_train_cache,
        resize_width=args.resize_width,
        crop_size=args.crop_size,
        frame_stride=args.frame_stride,
        max_triplets_per_seq=args.max_triplets_per_seq,
        augment=True,
    )
    val_ds = VisDroneConcealmentDatasetV2(
        sequences_root=args.val_seqs,
        gmc_cache_dir=args.gmc_val_cache,
        resize_width=args.resize_width,
        crop_size=args.crop_size,
        frame_stride=4,
        max_triplets_per_seq=80,
        loss_rate_range=(0.15, 0.35),
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.workers > 0),
        worker_init_fn=_worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        worker_init_fn=_worker_init_fn,
    )

    model = GatedNAFConcealer(base_ch=args.base_ch).to(device)
    criterion = DetectionGuidedConcealmentLoss(
        l1_weight=1.0,
        ssim_weight=args.ssim_weight,
        edge_weight=args.edge_weight,
        feat_weight=args.feat_weight if args.yolo_weights is not None else 0.0,
        yolo_weights=args.yolo_weights,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / max(1, args.warmup_epochs)
        progress = (ep_idx - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 1
    best_gain = -1e9
    best_psnr = -1.0
    history: list[dict[str, float]] = []

    if args.resume:
        for cand in [out_dir / "last_concealer_v2.pt", (args.drive_dir / "last_concealer_v2.pt") if args.drive_dir else None]:
            if cand is not None and cand.exists():
                ckpt = torch.load(str(cand), map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])
                scheduler.load_state_dict(ckpt["scheduler_state"])
                start_epoch = int(ckpt["epoch"]) + 1
                best_gain = float(ckpt.get("best_gain", -1e9))
                best_psnr = float(ckpt.get("best_psnr", -1.0))
                history = list(ckpt.get("history", []))
                print(f"Resume edildi: {cand} (epoch {start_epoch}'den devam)")
                break

    params = sum(p.numel() for p in model.parameters())
    print(
        f"Concealer v2 eğitimi | Device={device} | AMP={amp_dtype if use_amp else 'off'} | "
        f"Teacher={'ON' if args.yolo_weights else 'OFF'} | Width={args.resize_width} | "
        f"Crop={args.crop_size} | Train={len(train_ds)} | Val={len(val_ds)} | Params={params:,}"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_feat = 0.0

        for inp, target, mask in train_loader:
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(inp)
                loss, parts = criterion(pred, target, mask)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += float(loss.item())
            running_feat += parts["feat"]

        scheduler.step()
        train_loss = running_loss / max(len(train_loader), 1)
        train_feat = running_feat / max(len(train_loader), 1)
        val_m = evaluate(model, val_loader, criterion, device, use_amp, amp_dtype)
        elapsed = time.perf_counter() - t0

        gain = val_m["val_masked_psnr"] - val_m["mc_prev_psnr"]
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "train_feat": train_feat,
            **val_m,
            "psnr_gain_vs_mc_prev": gain,
            "epoch_sec": elapsed,
        }
        history.append(row)

        saved_mark = ""
        if gain > best_gain:
            best_gain = gain
            best_psnr = val_m["val_masked_psnr"]
            saved_mark = " *BEST"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_ch": args.base_ch,
                    "resize_width": args.resize_width,
                    "epoch": epoch,
                    "val_masked_psnr": best_psnr,
                    "val_ssim": val_m["val_ssim"],
                    "mc_prev_psnr": val_m["mc_prev_psnr"],
                    "psnr_gain": best_gain,
                    "yolo_teacher": str(args.yolo_weights) if args.yolo_weights else None,
                },
                out_dir / "best_concealer_v2.pt",
            )

        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "base_ch": args.base_ch,
                "epoch": epoch,
                "best_gain": best_gain,
                "best_psnr": best_psnr,
                "history": history,
            },
            out_dir / "last_concealer_v2.pt",
        )
        (out_dir / "history_v2.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        _sync_to_drive(out_dir, args.drive_dir)

        print(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"TrLoss={train_loss:.4f} (feat={train_feat:.4f}) | ValLoss={val_m['val_loss']:.4f} | "
            f"PSNR={val_m['val_masked_psnr']:.2f} dB (mc_prev: {val_m['mc_prev_psnr']:.2f}, {gain:+.2f}) | "
            f"SSIM={val_m['val_ssim']:.4f} | {elapsed:.1f}s{saved_mark}"
        )

    print(f"\nConcealer v2 eğitimi tamamlandı. En iyi kazanç: {best_gain:+.2f} dB (PSNR={best_psnr:.2f} dB)")


if __name__ == "__main__":
    main()
