from __future__ import annotations

import argparse
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.concealment.gmc import GlobalMotionCompensator


def _resize_frame(img: np.ndarray, resize_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if resize_width and w != resize_width:
        new_h = max(2, int(round(h * (resize_width / float(w)))) // 2 * 2)
        img = cv2.resize(img, (resize_width, new_h), interpolation=cv2.INTER_AREA)
    return img


def _process_sequence(args_tuple: tuple[str, str, int, float, bool]) -> tuple[str, int, int, float]:
    seq_dir_str, out_path_str, resize_width, scale, use_homography = args_tuple
    cv2.setNumThreads(1)

    seq_dir = Path(seq_dir_str)
    out_path = Path(out_path_str)
    frames = sorted(p for p in seq_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(frames) < 2:
        return seq_dir.name, 0, 0, 0.0

    t0 = time.perf_counter()
    gmc = GlobalMotionCompensator(
        scale=scale,
        max_corners=120,
        quality_level=0.015,
        min_distance=8,
        min_inliers=8,
        use_homography=use_homography,
    )

    n_pairs = len(frames) - 1
    homographies = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], n_pairs, axis=0)
    valid = np.zeros(n_pairs, dtype=bool)
    frame_names = np.array([p.name for p in frames])

    prev_img = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if prev_img is None:
        raise RuntimeError(f"Görüntü okunamadı: {frames[0]}")
    prev_img = _resize_frame(prev_img, resize_width)
    zero_mask = np.zeros(prev_img.shape[:2], dtype=np.uint8)

    for i in range(1, len(frames)):
        curr_img = cv2.imread(str(frames[i]), cv2.IMREAD_COLOR)
        if curr_img is None:
            continue
        curr_img = _resize_frame(curr_img, resize_width)
        if curr_img.shape != prev_img.shape:
            prev_img = curr_img
            zero_mask = np.zeros(curr_img.shape[:2], dtype=np.uint8)
            continue

        H = gmc.estimate_homography(curr_img, prev_img, zero_mask)
        if H is not None:
            homographies[i - 1] = H.astype(np.float32)
            valid[i - 1] = True
        prev_img = curr_img

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        homographies=homographies,
        valid=valid,
        frame_names=frame_names,
        resize_width=np.int32(resize_width),
    )
    elapsed = time.perf_counter() - t0
    return seq_dir.name, n_pairs, int(valid.sum()), elapsed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline 8-DoF Homography GMC precomputer for VisDrone-MOT")
    p.add_argument("--seqs", type=Path, required=True, help="VisDrone2019-MOT-<split>/sequences klasörü")
    p.add_argument("--output", type=Path, required=True, help="Çıktı .npz klasörü")
    p.add_argument("--resize-width", type=int, default=960)
    p.add_argument("--gmc-scale", type=float, default=0.33, help="960px için ~320px GMC ölçeği")
    p.add_argument("--affine-only", action="store_true", help="Homography yerine 4-DoF Affine zorla")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--drive-backup", type=Path, default=None, help="İsteğe bağlı .tar.gz yedek yolu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seq_dirs = sorted(p for p in args.seqs.iterdir() if p.is_dir())
    if not seq_dirs:
        raise FileNotFoundError(f"Sekans klasörü bulunamadı: {args.seqs}")

    tasks = []
    skipped = 0
    for seq_dir in seq_dirs:
        out_file = args.output / f"{seq_dir.name}.npz"
        if out_file.exists() and not args.overwrite:
            skipped += 1
            continue
        tasks.append((str(seq_dir), str(out_file), args.resize_width, args.gmc_scale, not args.affine_only))

    print(
        f"GMC precompute | Toplam sekans={len(seq_dirs)} | Atlanan={skipped} | "
        f"İşlenecek={len(tasks)} | Workers={args.workers} | Width={args.resize_width} | "
        f"Homography={not args.affine_only}"
    )

    total_pairs = 0
    total_valid = 0
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_process_sequence, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="GMC Cache"):
                name, n_pairs, n_valid, elapsed = fut.result()
                total_pairs += n_pairs
                total_valid += n_valid
                rate = (100.0 * n_valid / max(n_pairs, 1))
                tqdm.write(f"  {name}: {n_valid}/{n_pairs} valid ({rate:.1f}%) | {elapsed:.1f}s")

    if total_pairs > 0:
        print(f"Tamamlandı: {total_valid}/{total_pairs} geçerli matris ({100.0 * total_valid / total_pairs:.1f}%)")

    if args.drive_backup is not None:
        args.drive_backup.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.drive_backup, "w:gz") as tar:
            tar.add(args.output, arcname=args.output.name)
        print(f"Drive yedek arşivi oluşturuldu: {args.drive_backup}")


if __name__ == "__main__":
    main()
