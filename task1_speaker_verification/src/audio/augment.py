"""Waveform and spectral augmentations for robust speaker verification training."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def augment_waveform(
    wav: np.ndarray,
    rng: np.random.Generator | None = None,
    noise_prob: float = 0.6,
    gain_prob: float = 0.5,
) -> np.ndarray:
    """Apply lightweight gain jitter and additive white/pink noise."""
    if rng is None:
        rng = np.random.default_rng()

    x = np.asarray(wav, dtype=np.float32).copy()
    if x.size == 0:
        return x

    if rng.random() < gain_prob:
        gain_db = float(rng.uniform(-6.0, 6.0))
        x = x * float(10.0 ** (gain_db / 20.0))

    if rng.random() < noise_prob:
        rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
        if rms > 1e-5:
            snr_db = float(rng.uniform(10.0, 25.0))
            noise_rms = rms / float(10.0 ** (snr_db / 20.0))
            noise = rng.standard_normal(x.size).astype(np.float32)
            # 50% chance of low-pass/pink-ish noise for room rumble realism
            if rng.random() < 0.5 and x.size > 4:
                noise = np.convolve(noise, np.ones(4, dtype=np.float32) / 4.0, mode="same")
            n_cur_rms = float(np.sqrt(np.mean(np.square(noise)) + 1e-12))
            x = x + noise * (noise_rms / n_cur_rms)

    return np.clip(x, -0.99, 0.99).astype(np.float32)


class SpecAugment(nn.Module):
    """Frequency and time masking applied to `(B, C, T)` MFCC tensors during training."""

    def __init__(
        self,
        freq_mask_param: int = 12,
        time_mask_param: int = 20,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
    ) -> None:
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        out = x.clone()
        bsz, n_freq, n_time = out.shape
        device = out.device

        for _ in range(self.n_freq_masks):
            f_len = torch.randint(0, min(self.freq_mask_param, n_freq) + 1, (bsz,), device=device)
            f0 = torch.randint(0, max(1, n_freq - self.freq_mask_param + 1), (bsz,), device=device)
            f_idx = torch.arange(n_freq, device=device).unsqueeze(0)
            mask = (f_idx >= f0.unsqueeze(1)) & (f_idx < (f0 + f_len).unsqueeze(1))
            out.masked_fill_(mask.unsqueeze(-1), 0.0)

        for _ in range(self.n_time_masks):
            t_cap = min(self.time_mask_param, max(1, n_time // 4))
            t_len = torch.randint(0, t_cap + 1, (bsz,), device=device)
            t0 = torch.randint(0, max(1, n_time - t_cap + 1), (bsz,), device=device)
            t_idx = torch.arange(n_time, device=device).unsqueeze(0)
            mask = (t_idx >= t0.unsqueeze(1)) & (t_idx < (t0 + t_len).unsqueeze(1))
            out.masked_fill_(mask.unsqueeze(1), 0.0)

        return out
