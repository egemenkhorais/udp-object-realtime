from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.concealment import (
    MaskedConcealmentLoss,
    SpatioTemporalUNet,
    VisDroneConcealmentDataset,
    ssim_value,
)


def masked_psnr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    mask_3 = mask.expand_as(pred)
    mse = (((pred - target) ** 2) * mask_3).sum() / (mask_3.sum() + 1e-8)
    mse_val = float(mse.item())
    if mse_val <= 1e-10:
        return 60.0
    return 10.0 * math.log10(1.0 / mse_val)


def evaluate(
    model: SpatioTemporalUNet,
    loader: DataLoader,
    criterion: MaskedConcealmentLoss,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_prev_psnr = 0.0
    total_prev_ssim = 0.0
    n_batches = 0

    with torch.inference_mode():
        for inp, target, mask in loader:
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(inp)
                loss = criterion(pred, target, mask)

            # Aynı maskede prev baseline (corrupted*(1-M) + prev*M)
            prev_baseline = inp[:, 0:3] * (1.0 - mask) + inp[:, 3:6] * mask

            total_loss += float(loss.item())
            total_psnr += masked_psnr(pred.float(), target.float(), mask.float())
            total_ssim += float(ssim_value(pred.float(), target.float()).item())
            total_prev_psnr += masked_psnr(prev_baseline.float(), target.float(), mask.float())
            total_prev_ssim += float(ssim_value(prev_baseline.float(), target.float()).item())
            n_batches += 1

    denom = max(n_batches, 1)
    return {
        "val_loss": total_loss / denom,
        "val_masked_psnr": total_psnr / denom,
        "val_ssim": total_ssim / denom,
        "prev_masked_psnr": total_prev_psnr / denom,
        "prev_ssim": total_prev_ssim / denom,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SpatioTemporalUNet UDP packet-loss concealment trainer")
    p.add_argument("--train-seqs", type=str, required=True, help="VisDrone2019-MOT-train/sequences yolu")
    p.add_argument("--val-seqs", type=str, required=True, help="VisDrone2019-MOT-val/sequences yolu")
    p.add_argument("--output", type=str, default="runs/phase4_concealer", help="Çıktı klasörü")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base-ch", type=int, default=24)
    p.add_argument("--frame-stride", type=int, default=2, help="Ardışık çift örnekleme aralığı")
    p.add_argument("--max-pairs-per-seq", type=int, default=200, help="Sekans başına max kare çifti")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    use_amp = device.type == "cuda"

    train_ds = VisDroneConcealmentDataset(
        sequences_root=args.train_seqs,
        crop_size=args.crop_size,
        frame_stride=args.frame_stride,
        max_pairs_per_seq=args.max_pairs_per_seq,
        augment=True,
    )
    val_ds = VisDroneConcealmentDataset(
        sequences_root=args.val_seqs,
        crop_size=args.crop_size,
        frame_stride=4,
        max_pairs_per_seq=80,
        loss_rate_range=(0.15, 0.25),
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = SpatioTemporalUNet(base_ch=args.base_ch).to(device)
    criterion = MaskedConcealmentLoss(l1_weight=1.0, ssim_weight=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"Eğitim başlıyor | Device={device} | AMP={use_amp} | "
        f"Train çift={len(train_ds)} | Val çift={len(val_ds)} | "
        f"Params={sum(p.numel() for p in model.parameters()):,}"
    )

    history: list[dict[str, float]] = []
    best_psnr = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0

        for inp, target, mask in train_loader:
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(inp)
                loss = criterion(pred, target, mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

        scheduler.step()
        train_loss = running_loss / max(len(train_loader), 1)
        val_metrics = evaluate(model, val_loader, criterion, device, use_amp)
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            **val_metrics,
            "epoch_sec": elapsed,
        }
        history.append(row)

        gain = row["val_masked_psnr"] - row["prev_masked_psnr"]
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"TrainLoss={train_loss:.4f} | ValLoss={row['val_loss']:.4f} | "
            f"MaskedPSNR={row['val_masked_psnr']:.2f} dB (prev: {row['prev_masked_psnr']:.2f}, +{gain:.2f}) | "
            f"SSIM={row['val_ssim']:.4f} (prev: {row['prev_ssim']:.4f}) | {elapsed:.1f}s"
        )

        if row["val_masked_psnr"] > best_psnr:
            best_psnr = row["val_masked_psnr"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_ch": args.base_ch,
                    "epoch": epoch,
                    "val_masked_psnr": best_psnr,
                    "val_ssim": row["val_ssim"],
                    "prev_masked_psnr": row["prev_masked_psnr"],
                },
                out_dir / "best_concealer.pt",
            )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nEğitim tamamlandı. En iyi Masked PSNR: {best_psnr:.2f} dB -> {out_dir / 'best_concealer.pt'}")


if __name__ == "__main__":
    main()