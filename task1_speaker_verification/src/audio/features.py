"""MFCC (+Delta+Delta-Delta) and Kaldi Fbank feature extraction."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torchaudio

from src.audio.preprocess import extract_voiced_audio, preprocess_waveform


class MFCCExtractor(nn.Module):
    """Differentiable GPU/CPU 40-MFCC + Δ + ΔΔ (120-dim) extractor with CMVN.

    Using the identical extractor inside training and inference avoids any
    train/serving feature skew.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 64,
        f_min: float = 20.0,
        f_max: float = 7600.0,
        delta_win_length: int = 5,
    ) -> None:
        super().__init__()
        self.n_mfcc = n_mfcc
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "win_length": win_length,
                "hop_length": hop_length,
                "n_mels": n_mels,
                "f_min": f_min,
                "f_max": f_max,
                "window_fn": torch.hann_window,
            },
        )
        self.delta_win_length = delta_win_length

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Transform waveform batch `(B, S)` -> CMVN MFCC+Δ+ΔΔ `(B, 3*n_mfcc, T)`."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        # Ensure float32 for FFT stability under AMP
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            x = wav.float()
            mfcc = self.mfcc(x)  # (B, n_mfcc, T)
            if mfcc.size(-1) < self.delta_win_length:
                pad_t = self.delta_win_length - mfcc.size(-1)
                mfcc = torch.nn.functional.pad(mfcc, (0, pad_t), mode="replicate")
            d1 = torchaudio.functional.compute_deltas(mfcc, win_length=self.delta_win_length)
            d2 = torchaudio.functional.compute_deltas(d1, win_length=self.delta_win_length)
            feats = torch.cat([mfcc, d1, d2], dim=1)  # (B, 120, T)

            # Per-utterance Cepstral Mean and Variance Normalization (CMVN)
            mean = feats.mean(dim=-1, keepdim=True)
            std = feats.std(dim=-1, keepdim=True).clamp_min(1e-5)
            feats = (feats - mean) / std
        return feats


_CPU_MFCC_EXTRACTOR: MFCCExtractor | None = None


def get_cpu_mfcc_extractor() -> MFCCExtractor:
    """Lazy singleton CPU MFCC extractor for baseline and numpy utilities."""
    global _CPU_MFCC_EXTRACTOR
    if _CPU_MFCC_EXTRACTOR is None:
        _CPU_MFCC_EXTRACTOR = MFCCExtractor().eval()
    return _CPU_MFCC_EXTRACTOR


def extract_mfcc_np(
    wav: np.ndarray,
    sr: int = 16000,
    use_vad: bool = True,
    preprocess: bool = True,
) -> np.ndarray:
    """Extract `(120, T)` MFCC+Δ+ΔΔ features with voiced-only CMVN as float32 numpy."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if preprocess and x.size > 0:
        x = preprocess_waveform(x, sr=sr)

    if use_vad and x.size > 0:
        voiced, _, _ = extract_voiced_audio(x, sr=sr)
        if voiced.size >= int(0.4 * sr):
            x = voiced

    if x.size < 400:
        x = np.pad(x, (0, max(400 - x.size, 0)))

    extractor = get_cpu_mfcc_extractor()
    with torch.no_grad():
        tensor = torch.from_numpy(x).unsqueeze(0)
        feats = extractor(tensor).squeeze(0).cpu().numpy()
    return feats.astype(np.float32)


def extract_utterance_stats(mfcc_120: np.ndarray) -> np.ndarray:
    """Aggregate `(120, T)` MFCC features into a fixed 480-dim statistics vector.

    Computes [mean, std, median, IQR] per coefficient across time frames.
    """
    feats = np.asarray(mfcc_120, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] == 0:
        raise ValueError(f"Expected 2D (C, T) MFCC array, got shape {feats.shape}")

    mean = np.mean(feats, axis=1)
    std = np.std(feats, axis=1)
    median = np.median(feats, axis=1)
    q75 = np.percentile(feats, 75, axis=1)
    q25 = np.percentile(feats, 25, axis=1)
    iqr = q75 - q25

    stats = np.concatenate([mean, std, median, iqr], axis=0).astype(np.float32)
    norm = float(np.linalg.norm(stats))
    if norm > 1e-8:
        stats = stats / norm
    return stats


def extract_kaldi_fbank(
    wav: np.ndarray,
    sr: int = 16000,
    num_mel_bins: int = 80,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
) -> np.ndarray:
    """Extract 80-bin Kaldi log-Mel filterbanks with CMN for WeSpeaker ONNX models.

    CRITICAL: WeSpeaker expects int16-scale amplitude (`wav * 32768.0`) before
    calling `torchaudio.compliance.kaldi.fbank`, followed by utterance CMN.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < int(0.05 * sr):
        x = np.pad(x, (0, max(int(0.05 * sr) - x.size, 0)))

    tensor = torch.from_numpy(x).unsqueeze(0) * 32768.0
    feats = torchaudio.compliance.kaldi.fbank(
        tensor,
        num_mel_bins=num_mel_bins,
        frame_length=frame_length,
        frame_shift=frame_shift,
        dither=0.0,
        sample_frequency=float(sr),
        window_type="hamming",
        use_energy=False,
    )
    feats = feats - feats.mean(dim=0, keepdim=True)
    return feats.numpy().astype(np.float32)
