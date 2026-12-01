from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(slots=True)
class ChannelConfig:
    mode: str = "none"         # "none" | "bernoulli" | "gilbert_elliott"
    loss_rate: float = 0.0     # [0.0, 1.0]
    burst_length: float = 4.0  # Gilbert-Elliott ortalama ardışık kayıp paket sayısı
    seed: int = 42


class LossChannel:
    def __init__(self, config: ChannelConfig) -> None:
        self.config = config
        self._rng = random.Random(config.seed)
        self._in_bad_state = False

        self.sent_packets = 0
        self.dropped_packets = 0

        # Gilbert-Elliott geçiş olasılıkları
        p = min(max(config.loss_rate, 0.0), 1.0)
        burst = max(config.burst_length, 1.0)
        self._p_bg = 1.0 / burst                           # BAD -> GOOD
        self._p_gb = (p * self._p_bg) / (1.0 - p) if p < 1.0 else 1.0  # GOOD -> BAD

    def should_drop(self) -> bool:
        self.sent_packets += 1
        mode = self.config.mode
        p = self.config.loss_rate

        if mode == "none" or p <= 0.0:
            return False
        if p >= 1.0:
            self.dropped_packets += 1
            return True

        if mode == "bernoulli":
            drop = self._rng.random() < p
        elif mode == "gilbert_elliott":
            if self._in_bad_state:
                if self._rng.random() < self._p_bg:
                    self._in_bad_state = False
            else:
                if self._rng.random() < self._p_gb:
                    self._in_bad_state = True
            drop = self._in_bad_state
        else:
            raise ValueError(f"Bilinmeyen kanal modu: {mode!r}")

        if drop:
            self.dropped_packets += 1
        return drop

    @property
    def observed_loss_rate(self) -> float:
        if self.sent_packets == 0:
            return 0.0
        return self.dropped_packets / self.sent_packets