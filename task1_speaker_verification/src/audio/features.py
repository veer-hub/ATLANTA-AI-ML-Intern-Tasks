"""MFCC (+Delta+Delta-Delta) and Kaldi Fbank feature extraction.

Provides both:
- Pure NumPy/SciPy implementations (zero torch/torchaudio required for lean Vercel serving)
- Differentiable PyTorch/Torchaudio `MFCCExtractor` module for GPU training
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from src.audio.preprocess import extract_voiced_audio, preprocess_waveform

try:
    import torch
    import torch.nn as nn
    import torchaudio

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised on zero-torch serverless runtime
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    torchaudio = None  # type: ignore[assignment]
    HAS_TORCH = False


def _hz_to_mel_htk(freq: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _mel_to_hz_htk(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _build_htk_mel_filterbank(
    n_freqs: int,
    f_min: float,
    f_max: float,
    n_mels: int,
    sample_rate: int,
) -> np.ndarray:
    """Create `(n_freqs, n_mels)` HTK mel filterbank matching torchaudio (norm=None)."""
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    m_min = float(_hz_to_mel_htk(f_min))
    m_max = float(_hz_to_mel_htk(f_max))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz_htk(m_pts)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]

    down_slopes = (-1.0 * slopes[:, :-2]) / np.maximum(f_diff[:-1][np.newaxis, :], 1e-12)
    up_slopes = slopes[:, 2:] / np.maximum(f_diff[1:][np.newaxis, :], 1e-12)
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    return fb.astype(np.float32)


def _compute_deltas_np(specgram: np.ndarray, win_length: int = 5) -> np.ndarray:
    """Exact NumPy equivalent of `torchaudio.functional.compute_deltas` (replicate pad)."""
    n = (win_length - 1) // 2
    denom = float(2 * sum(i * i for i in range(1, n + 1)))
    padded = np.pad(specgram, ((0, 0), (n, n)), mode="edge")
    kernel = np.arange(-n, n + 1, dtype=np.float32) / denom
    # Cross-correlation along time axis
    out = np.zeros_like(specgram, dtype=np.float32)
    for k_idx, weight in enumerate(kernel):
        out += weight * padded[:, k_idx : k_idx + specgram.shape[1]]
    return out


_MEL_FB_CACHE: dict[tuple[int, float, float, int, int], np.ndarray] = {}


def _get_mel_fb(n_freqs: int, f_min: float, f_max: float, n_mels: int, sr: int) -> np.ndarray:
    key = (n_freqs, f_min, f_max, n_mels, sr)
    fb = _MEL_FB_CACHE.get(key)
    if fb is None:
        fb = _build_htk_mel_filterbank(n_freqs, f_min, f_max, n_mels, sr)
        _MEL_FB_CACHE[key] = fb
    return fb


def extract_mfcc_np_pure(
    wav: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 40,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    n_mels: int = 64,
    f_min: float = 20.0,
    f_max: float = 7600.0,
    delta_win_length: int = 5,
) -> np.ndarray:
    """Pure NumPy/SciPy `(120, T)` MFCC+Δ+ΔΔ matching `torchaudio.transforms.MFCC`."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    # Match torch.stft(center=True, pad_mode='reflect')
    pad_amount = n_fft // 2
    if x.size <= pad_amount:
        x = np.pad(x, (0, pad_amount + 1 - x.size))
    x_pad = np.pad(x, (pad_amount, pad_amount), mode="reflect")

    n_frames = 1 + (x_pad.size - n_fft) // hop_length
    strides = (x_pad.strides[0] * hop_length, x_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(x_pad, shape=(n_frames, n_fft), strides=strides).copy()

    # Center Hann window of length `win_length` inside `n_fft` frame
    hann = np.hanning(win_length + 1)[:-1].astype(np.float32)  # periodic=True matches torch.hann_window
    window = np.zeros(n_fft, dtype=np.float32)
    win_start = (n_fft - win_length) // 2
    window[win_start : win_start + win_length] = hann

    power_spec = np.abs(np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=1)) ** 2  # (T, n_freqs)
    fb = _get_mel_fb(n_fft // 2 + 1, f_min, f_max, n_mels, sr)  # (n_freqs, n_mels)
    mel_spec = np.matmul(power_spec, fb)  # (T, n_mels)

    # Match Torchaudio AmplitudeToDB(stype='power', top_db=80.0)
    db_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    top_db = 80.0
    max_db = float(np.max(db_mel)) if db_mel.size > 0 else 0.0
    db_mel = np.maximum(db_mel, max_db - top_db)

    # Match Torchaudio create_dct(norm='ortho')[:n_mfcc]
    mfcc = dct(db_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc].T.astype(np.float32)  # (n_mfcc, T)

    if mfcc.shape[1] < delta_win_length:
        pad_t = delta_win_length - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_t)), mode="edge")

    d1 = _compute_deltas_np(mfcc, win_length=delta_win_length)
    d2 = _compute_deltas_np(d1, win_length=delta_win_length)
    feats = np.concatenate([mfcc, d1, d2], axis=0)  # (120, T)

    mean = feats.mean(axis=-1, keepdims=True)
    std = np.maximum(feats.std(axis=-1, keepdims=True), 1e-5)
    feats = (feats - mean) / std
    return feats.astype(np.float32)


def extract_kaldi_fbank_pure(
    wav: np.ndarray,
    sr: int = 16000,
    num_mel_bins: int = 80,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
    preemphasis: float = 0.97,
) -> np.ndarray:
    """Pure NumPy/SciPy 80-bin Kaldi log-Mel Fbank with CMN for WeSpeaker ONNX."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < int(0.05 * sr):
        x = np.pad(x, (0, max(int(0.05 * sr) - x.size, 0)))

    # Match int16 amplitude scaling used by Kaldi/WeSpeaker
    x = x * 32768.0
    win_len = max(1, int(sr * frame_length / 1000.0))
    hop_len = max(1, int(sr * frame_shift / 1000.0))
    n_fft = 1
    while n_fft < win_len:
        n_fft *= 2

    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size))
    n_frames = 1 + (x.size - win_len) // hop_len
    strides = (x.strides[0] * hop_len, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, win_len), strides=strides).copy()

    # Remove DC offset per frame (Kaldi default remove_dc_offset=True)
    frames -= frames.mean(axis=1, keepdims=True)
    # Pre-emphasis per frame
    if preemphasis > 0.0 and win_len > 1:
        frames[:, 1:] -= preemphasis * frames[:, :-1]
        frames[:, 0] *= 1.0 - preemphasis

    # Hamming window (periodic=False matches Kaldi default)
    window = np.hamming(win_len).astype(np.float32)
    frames *= window[np.newaxis, :]

    power_spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    fb = _get_mel_fb(n_fft // 2 + 1, 20.0, float(sr / 2.0), num_mel_bins, sr)
    mel_energies = np.matmul(power_spec, fb)
    log_mel = np.log(np.maximum(mel_energies, 1.1920929e-7)).astype(np.float32)

    # Utterance-level Cepstral Mean Normalization (CMN)
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel.astype(np.float32)


if HAS_TORCH:

    class MFCCExtractor(nn.Module):
        """Differentiable GPU/CPU 40-MFCC + Δ + ΔΔ (120-dim) extractor with CMVN."""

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
            with torch.amp.autocast(device_type=wav.device.type, enabled=False):
                x = wav.float()
                mfcc = self.mfcc(x)
                if mfcc.size(-1) < self.delta_win_length:
                    pad_t = self.delta_win_length - mfcc.size(-1)
                    mfcc = torch.nn.functional.pad(mfcc, (0, pad_t), mode="replicate")
                d1 = torchaudio.functional.compute_deltas(mfcc, win_length=self.delta_win_length)
                d2 = torchaudio.functional.compute_deltas(d1, win_length=self.delta_win_length)
                feats = torch.cat([mfcc, d1, d2], dim=1)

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

    if HAS_TORCH:
        extractor = get_cpu_mfcc_extractor()
        with torch.no_grad():
            tensor = torch.from_numpy(x).unsqueeze(0)
            feats = extractor(tensor).squeeze(0).cpu().numpy()
        return feats.astype(np.float32)

    return extract_mfcc_np_pure(x, sr=sr)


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
    """Extract 80-bin Kaldi log-Mel filterbanks with CMN for WeSpeaker ONNX models."""
    if HAS_TORCH:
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

    return extract_kaldi_fbank_pure(
        wav,
        sr=sr,
        num_mel_bins=num_mel_bins,
        frame_length=frame_length,
        frame_shift=frame_shift,
    )
