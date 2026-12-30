from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.concealment.gmc import GlobalMotionCompensator
from src.transport.channel import ChannelConfig, LossChannel
from src.transport.packetizer import interleave_order, tile_bounds


class VisDroneConcealmentDatasetV2(Dataset):
    """
    AeroStream-Vision v2 Dataset:
      - Samples (t-2, t-1, t) frame triplets from VisDrone-MOT sequences.
      - Uses precomputed 8-DoF Homography `.npz` cache when available (4x faster on Colab),
        composing H_{t-2 -> t} = H_{t-1 -> t} @ H_{t-2 -> t-1} in microseconds.
      - Applies 2D interleaved Gilbert-Elliott tile loss (8x8 or 10x10).
      - Applies JPEG compression jitter (Q=45..80) + simulated prior-frame concealment
        error propagation with matching `stale_age` map to close the train-test gap.
    Returns:
      inp: (11, H, W) [corrupted_t, warped_prev1, warped_prev2, loss_mask, stale_age]
      target: (3, H, W) clean RGB frame t
      mask: (1, H, W) binary loss mask (1 = missing)
    """

    def __init__(
        self,
        sequences_root: str | Path,
        gmc_cache_dir: str | Path | None = None,
        resize_width: int = 960,
        crop_size: int | None = 384,
        loss_rate_range: tuple[float, float] = (0.05, 0.35),
        burst_length_range: tuple[float, float] = (2.0, 7.0),
        frame_stride: int = 2,
        augment: bool = True,
        max_triplets_per_seq: int | None = 220,
        jpeg_prob: float = 0.70,
        drift_prob: float = 0.40,
    ) -> None:
        self.sequences_root = Path(sequences_root)
        self.gmc_cache_dir = Path(gmc_cache_dir) if gmc_cache_dir is not None else None
        self.resize_width = resize_width
        self.crop_size = crop_size
        self.loss_rate_range = loss_rate_range
        self.burst_length_range = burst_length_range
        self.augment = augment
        self.jpeg_prob = jpeg_prob
        self.drift_prob = drift_prob

        self._fallback_gmc = GlobalMotionCompensator(scale=min(0.4, 280.0 / max(resize_width, 1)), use_homography=True)
        self._gmc_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._interleave_cache: dict[tuple[int, int], list[int]] = {}

        # (seq_name, frame_idx_t, path_t2, path_t1, path_t)
        self.triplets: list[tuple[str, int, Path, Path, Path]] = []
        seq_dirs = sorted(p for p in self.sequences_root.iterdir() if p.is_dir())
        for seq_dir in seq_dirs:
            frames = sorted(seq_dir.glob("*.jpg"))
            seq_trips = [
                (seq_dir.name, i, frames[i - 2], frames[i - 1], frames[i])
                for i in range(2, len(frames), max(1, frame_stride))
            ]
            if max_triplets_per_seq is not None:
                seq_trips = seq_trips[:max_triplets_per_seq]
            self.triplets.extend(seq_trips)

            if self.gmc_cache_dir is not None:
                npz_path = self.gmc_cache_dir / f"{seq_dir.name}.npz"
                if npz_path.exists():
                    data = np.load(npz_path, allow_pickle=False)
                    self._gmc_cache[seq_dir.name] = (
                        data["homographies"].astype(np.float32),
                        data["valid"].astype(bool),
                    )

        if not self.triplets:
            raise ValueError(f"Sekanslarda (t-2, t-1, t) üçlüsü bulunamadı: {self.sequences_root}")

    def __len__(self) -> int:
        return len(self.triplets)

    def _load_bgr(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Görüntü okunamadı: {path}")
        h, w = img.shape[:2]
        if self.resize_width and w != self.resize_width:
            new_h = max(2, int(round(h * (self.resize_width / float(w)))) // 2 * 2)
            img = cv2.resize(img, (self.resize_width, new_h), interpolation=cv2.INTER_AREA)
        return img

    def _get_order(self, rows: int, cols: int, interleaved: bool) -> list[int]:
        if not interleaved:
            return list(range(rows * cols))
        key = (rows, cols)
        if key not in self._interleave_cache:
            self._interleave_cache[key] = interleave_order(rows, cols)
        return self._interleave_cache[key]

    def _sample_tile_mask(self, h: int, w: int, rows: int, cols: int, interleaved: bool) -> np.ndarray:
        rate = random.uniform(*self.loss_rate_range)
        mode = "gilbert_elliott" if random.random() < 0.85 else "bernoulli"
        burst = random.uniform(*self.burst_length_range)
        ch = LossChannel(ChannelConfig(mode=mode, loss_rate=rate, burst_length=burst, seed=random.randint(0, 10**9)))

        order = self._get_order(rows, cols, interleaved)
        mask = np.zeros((h, w), dtype=np.float32)
        for tid in order:
            if ch.should_drop():
                y1, y2, x1, x2 = tile_bounds(h, w, rows, cols, tid)
                mask[y1:y2, x1:x2] = 1.0

        if mask.sum() == 0:
            tid = random.randrange(rows * cols)
            y1, y2, x1, x2 = tile_bounds(h, w, rows, cols, tid)
            mask[y1:y2, x1:x2] = 1.0
        return mask

    @staticmethod
    def _apply_jpeg(img: np.ndarray, q: int) -> np.ndarray:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return img
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return dec if dec is not None else img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_name, t_idx, p_t2, p_t1, p_t = self.triplets[idx]
        f_t2 = self._load_bgr(p_t2)
        f_t1 = self._load_bgr(p_t1)
        f_t = self._load_bgr(p_t)
        h, w = f_t.shape[:2]

        # Match shapes defensively
        if f_t1.shape[:2] != (h, w):
            f_t1 = cv2.resize(f_t1, (w, h), interpolation=cv2.INTER_AREA)
        if f_t2.shape[:2] != (h, w):
            f_t2 = cv2.resize(f_t2, (w, h), interpolation=cv2.INTER_AREA)

        # Sample grid (10x10 v2 primary, 8x8 for v1 compat) and interleaving
        rows, cols = (10, 10) if random.random() < 0.70 else (8, 8)
        interleaved = random.random() < 0.85
        mask = self._sample_tile_mask(h, w, rows, cols, interleaved)

        # Simulate prior-frame concealment error propagation & stale_age
        stale_age = np.zeros((h, w), dtype=np.float32)
        if self.augment and random.random() < self.drift_prob:
            prev_mask = self._sample_tile_mask(h, w, rows, cols, interleaved)
            if random.random() < 0.5:
                k = random.choice([3, 5])
                corrupt_prev = cv2.GaussianBlur(f_t1, (k, k), 0)
            else:
                corrupt_prev = cv2.GaussianBlur(f_t2, (3, 3), 0)
            pm_bool = prev_mask > 0
            f_t1 = f_t1.copy()
            f_t1[pm_bool] = corrupt_prev[pm_bool]
            age_val = random.uniform(0.2, 0.8)
            stale_age[pm_bool] = age_val

        # JPEG compression jitter on observed frames
        if self.augment and random.random() < self.jpeg_prob:
            q = random.randint(45, 80)
            f_t = self._apply_jpeg(f_t, q)
            f_t1 = self._apply_jpeg(f_t1, q)
            f_t2 = self._apply_jpeg(f_t2, q)

        # Fetch / compute Homography H_{t-1 -> t} and composed H_{t-2 -> t}
        H1 = None
        H2 = None
        cached = self._gmc_cache.get(seq_name)
        if cached is not None:
            h_arr, v_arr = cached
            if 0 <= t_idx - 1 < len(h_arr) and v_arr[t_idx - 1]:
                H1 = h_arr[t_idx - 1]
            if 0 <= t_idx - 2 < len(h_arr) and v_arr[t_idx - 2] and H1 is not None:
                H2 = H1 @ h_arr[t_idx - 2]
        else:
            mask_u8 = (mask > 0).astype(np.uint8)
            corrupt_for_gmc = f_t.copy()
            corrupt_for_gmc[mask_u8 > 0] = 0
            H1 = self._fallback_gmc.estimate_homography(corrupt_for_gmc, f_t1, mask_u8)
            H12 = self._fallback_gmc.estimate_homography(f_t1, f_t2, np.zeros((h, w), dtype=np.uint8))
            if H1 is not None and H12 is not None:
                H2 = H1 @ H12

        w_t1 = self._fallback_gmc.warp_with_matrix(f_t1, H1)
        w_t2 = self._fallback_gmc.warp_with_matrix(f_t2, H2)
        stale_w = self._fallback_gmc.warp_with_matrix(stale_age, H1, interpolation=cv2.INTER_NEAREST)

        rgb_t = cv2.cvtColor(f_t, cv2.COLOR_BGR2RGB)
        rgb_t1 = cv2.cvtColor(w_t1, cv2.COLOR_BGR2RGB)
        rgb_t2 = cv2.cvtColor(w_t2, cv2.COLOR_BGR2RGB)

        if self.crop_size is not None and h >= self.crop_size and w >= self.crop_size:
            cs = self.crop_size
            y0, x0 = 0, 0
            for _ in range(6):
                y0 = random.randint(0, h - cs)
                x0 = random.randint(0, w - cs)
                if mask[y0 : y0 + cs, x0 : x0 + cs].mean() >= 0.03:
                    break
            rgb_t = rgb_t[y0 : y0 + cs, x0 : x0 + cs]
            rgb_t1 = rgb_t1[y0 : y0 + cs, x0 : x0 + cs]
            rgb_t2 = rgb_t2[y0 : y0 + cs, x0 : x0 + cs]
            mask = mask[y0 : y0 + cs, x0 : x0 + cs]
            stale_w = stale_w[y0 : y0 + cs, x0 : x0 + cs]

        if self.augment and random.random() < 0.5:
            rgb_t = np.ascontiguousarray(rgb_t[:, ::-1])
            rgb_t1 = np.ascontiguousarray(rgb_t1[:, ::-1])
            rgb_t2 = np.ascontiguousarray(rgb_t2[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
            stale_w = np.ascontiguousarray(stale_w[:, ::-1])

        t_curr = torch.from_numpy(rgb_t).permute(2, 0, 1).float() / 255.0
        t_prev1 = torch.from_numpy(rgb_t1).permute(2, 0, 1).float() / 255.0
        t_prev2 = torch.from_numpy(rgb_t2).permute(2, 0, 1).float() / 255.0
        t_mask = torch.from_numpy(mask).unsqueeze(0).float()
        t_stale = torch.from_numpy(stale_w).unsqueeze(0).float().clamp_(0.0, 1.0)

        corrupted_t = t_curr * (1.0 - t_mask)
        inp = torch.cat([corrupted_t, t_prev1, t_prev2, t_mask, t_stale], dim=0)  # (11, H, W)
        return inp, t_curr, t_mask
