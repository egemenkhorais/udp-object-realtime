from __future__ import annotations

from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.concealment.gmc import GlobalMotionCompensator
from src.transport.channel import ChannelConfig, LossChannel


class VisDroneConcealmentDataset(Dataset):
    """
    VisDrone-MOT sekanslarından ardışık (t-1, t) kare çiftleri okur,
    anlık 8x8 Gilbert-Elliott / Bernoulli blok kaybı maskesi uygular.
    use_gmc=True iken önceki kareyi sağlam bloklara göre hizalayıp (warped_prev)
    ağa verir; böylece U-Net yalnızca hareketli nesne ve dikiş artığını öğrenir.
    """

    def __init__(
        self,
        sequences_root: str | Path,
        grid_rows: int = 8,
        grid_cols: int = 8,
        resize_width: int = 960,
        crop_size: int | None = 256,
        loss_rate_range: tuple[float, float] = (0.05, 0.30),
        burst_length_range: tuple[float, float] = (2.0, 6.0),
        frame_stride: int = 1,
        augment: bool = True,
        max_pairs_per_seq: int | None = None,
        use_gmc: bool = False,
    ) -> None:
        self.sequences_root = Path(sequences_root)
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.resize_width = resize_width
        self.crop_size = crop_size
        self.loss_rate_range = loss_rate_range
        self.burst_length_range = burst_length_range
        self.augment = augment
        self.use_gmc = use_gmc

        if self.use_gmc:
            # resize_width=960 veya 480 fark etmeksizin GMC'yi ~212px genişlikte çalıştır
            gmc_scale = min(0.5, 212.0 / max(self.resize_width or 960, 1))
            self.gmc: GlobalMotionCompensator | None = GlobalMotionCompensator(scale=gmc_scale)
        else:
            self.gmc = None

        self.pairs: list[tuple[Path, Path]] = []
        seq_dirs = sorted(p for p in self.sequences_root.iterdir() if p.is_dir())
        for seq_dir in seq_dirs:
            frames = sorted(seq_dir.glob("*.jpg"))
            seq_pairs = [
                (frames[i - 1], frames[i])
                for i in range(1, len(frames), frame_stride)
            ]
            if max_pairs_per_seq is not None:
                seq_pairs = seq_pairs[:max_pairs_per_seq]
            self.pairs.extend(seq_pairs)

        if not self.pairs:
            raise ValueError(f"Sekanslarda kare çifti bulunamadı: {self.sequences_root}")

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_bgr(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Görüntü okunamadı: {path}")
        h, w = img.shape[:2]
        if self.resize_width and w != self.resize_width:
            new_h = int(round(h * (self.resize_width / w)))
            img = cv2.resize(img, (self.resize_width, new_h), interpolation=cv2.INTER_AREA)
        return img

    def _sample_tile_mask(self, h: int, w: int) -> np.ndarray:
        rate = random.uniform(*self.loss_rate_range)
        mode = "gilbert_elliott" if random.random() < 0.85 else "bernoulli"
        burst = random.uniform(*self.burst_length_range)
        ch = LossChannel(ChannelConfig(mode=mode, loss_rate=rate, burst_length=burst))

        mask = np.zeros((h, w), dtype=np.float32)
        ys = np.linspace(0, h, self.grid_rows + 1, dtype=int)
        xs = np.linspace(0, w, self.grid_cols + 1, dtype=int)

        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                if ch.should_drop():
                    mask[ys[r] : ys[r + 1], xs[c] : xs[c + 1]] = 1.0

        if mask.sum() == 0:
            r = random.randrange(self.grid_rows)
            c = random.randrange(self.grid_cols)
            mask[ys[r] : ys[r + 1], xs[c] : xs[c + 1]] = 1.0
        return mask

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prev_path, curr_path = self.pairs[idx]
        prev_bgr = self._load_bgr(prev_path)
        curr_bgr = self._load_bgr(curr_path)
        h, w = curr_bgr.shape[:2]
        mask = self._sample_tile_mask(h, w)

        # GMC tüm kare üzerinden (kırpmadan önce) hesaplanmalı ki küresel kamera hareketi doğru bulunsun
        if self.gmc is not None:
            mask_u8 = (mask > 0).astype(np.uint8)
            corrupted_bgr = curr_bgr.copy()
            corrupted_bgr[mask_u8 > 0] = 0
            prev_bgr = self.gmc.warp_prev(corrupted_bgr, prev_bgr, mask_u8)

        prev_img = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2RGB)
        curr_img = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2RGB)

        if self.crop_size is not None and h >= self.crop_size and w >= self.crop_size:
            cs = self.crop_size
            y0, x0 = 0, 0
            for _ in range(5):
                y0 = random.randint(0, h - cs)
                x0 = random.randint(0, w - cs)
                if mask[y0 : y0 + cs, x0 : x0 + cs].mean() >= 0.02:
                    break
            prev_img = prev_img[y0 : y0 + cs, x0 : x0 + cs]
            curr_img = curr_img[y0 : y0 + cs, x0 : x0 + cs]
            mask = mask[y0 : y0 + cs, x0 : x0 + cs]

        if self.augment and random.random() < 0.5:
            prev_img = np.ascontiguousarray(prev_img[:, ::-1])
            curr_img = np.ascontiguousarray(curr_img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        prev_t = torch.from_numpy(prev_img).permute(2, 0, 1).float() / 255.0
        target_t = torch.from_numpy(curr_img).permute(2, 0, 1).float() / 255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        corrupted_t = target_t * (1.0 - mask_t)
        inp = torch.cat([corrupted_t, prev_t, mask_t], dim=0)  # (7, H, W)
        return inp, target_t, mask_t