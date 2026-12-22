"""Audio loading, normalization, lightweight VAD, and enrollment quality checks."""

from __future__ import annotations

import io
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.ndimage import binary_dilation
from scipy.signal import resample_poly

EPS = 1e-8


def load_audio(source: str | Path | bytes, target_sr: int = 16000) -> np.ndarray:
    """Load WAV/FLAC audio from a path or raw bytes as 16 kHz mono float32."""
    if isinstance(source, (bytes, bytearray)):
        buf = io.BytesIO(source)
        wav, sr = sf.read(buf, dtype="float32", always_2d=True)
    else:
        wav, sr = sf.read(str(source), dtype="float32", always_2d=True)

    # Convert multi-channel to mono
    mono = wav.mean(axis=1).astype(np.float32)

    if sr != target_sr and len(mono) > 0:
        g = gcd(int(sr), int(target_sr))
        mono = resample_poly(mono, int(target_sr) // g, int(sr) // g).astype(np.float32)

    return np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_rms_db(wav: np.ndarray) -> float:
    """Compute RMS level in dBFS."""
    if wav.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)) + 1e-12))
    return float(20.0 * np.log10(max(rms, 1e-6)))


def preprocess_waveform(
    wav: np.ndarray,
    sr: int = 16000,
    pre_emphasis: float = 0.97,
    target_dbfs: float = -25.0,
) -> np.ndarray:
    """Remove DC offset, apply pre-emphasis, and RMS-normalize safely."""
    del sr  # kept in signature for API consistency
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x

    # DC offset removal
    x = x - float(np.mean(x))

    # Peak RMS guard before normalizing pure silence
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))
    if rms < 1e-5:
        return x

    # Target RMS normalization
    target_rms = float(10.0 ** (target_dbfs / 20.0))
    gain = min(target_rms / rms, 20.0)
    x = x * gain

    # Pre-emphasis filter: y[t] = x[t] - pre_emphasis * x[t-1]
    if pre_emphasis > 0.0 and x.size > 1:
        y = np.empty_like(x)
        y[0] = x[0]
        y[1:] = x[1:] - pre_emphasis * x[:-1]
        x = y

    peak = float(np.max(np.abs(x)))
    if peak > 0.99:
        x = x * (0.99 / peak)

    return x.astype(np.float32)


def compute_vad_mask(
    wav: np.ndarray,
    sr: int = 16000,
    frame_ms: int = 25,
    hop_ms: int = 10,
    energy_thresh_db: float = -40.0,
    adaptive_offset_db: float = 18.0,
    hangover_frames: int = 8,
) -> np.ndarray:
    """Compute a frame-level boolean speech mask using energy + spectral/ZCR gating.

    Avoids C++ compiler dependencies (e.g. webrtcvad) on Windows while rejecting
    silence, DC hum, and high-frequency white hiss.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    frame_len = max(1, int(sr * frame_ms / 1000))
    hop_len = max(1, int(sr * hop_ms / 1000))

    if x.size < frame_len:
        if x.size == 0:
            return np.zeros(0, dtype=bool)
        rms_db = compute_rms_db(x)
        return np.array([rms_db > energy_thresh_db], dtype=bool)

    n_frames = 1 + (x.size - frame_len) // hop_len
    strides = (x.strides[0] * hop_len, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, frame_len), strides=strides)

    # Frame energy in dBFS
    frame_energy = np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12
    frame_db = 10.0 * np.log10(frame_energy)

    # Zero-crossing rate (rejects pure DC and extreme hiss)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    # Adaptive floor based on lower energy percentile
    noise_floor_db = float(np.percentile(frame_db, 15))
    peak_db = float(np.percentile(frame_db, 95))
    dyn_thresh_db = max(energy_thresh_db, min(noise_floor_db + 8.0, peak_db - adaptive_offset_db))

    energy_ok = frame_db > dyn_thresh_db
    # Spectral flatness via FFT power spectrum
    window = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 + 1e-12
    geo_mean = np.exp(np.mean(np.log(spec), axis=1))
    arith_mean = np.mean(spec, axis=1)
    flatness = geo_mean / arith_mean

    # Speech is harmonic/voiced-bursty: moderate ZCR and not flat white noise
    speech_ok = energy_ok & (flatness < 0.72) & (zcr > 0.002) & (zcr < 0.55)

    # Fallback: if recording is very tonal/clean test signal and energy_ok triggers
    if not np.any(speech_ok) and np.any(energy_ok):
        speech_ok = energy_ok

    if hangover_frames > 0 and np.any(speech_ok):
        speech_ok = binary_dilation(speech_ok, structure=np.ones(hangover_frames, dtype=bool))

    return speech_ok.astype(bool)


def extract_voiced_audio(
    wav: np.ndarray,
    sr: int = 16000,
    frame_ms: int = 25,
    hop_ms: int = 10,
    energy_thresh_db: float = -40.0,
    hangover_frames: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (voiced_wav, frame_mask, speech_ratio)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x, np.zeros(0, dtype=bool), 0.0

    mask = compute_vad_mask(
        x,
        sr=sr,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        energy_thresh_db=energy_thresh_db,
        hangover_frames=hangover_frames,
    )
    speech_ratio = float(np.mean(mask)) if mask.size > 0 else 0.0
    if not np.any(mask):
        return np.zeros(0, dtype=np.float32), mask, 0.0

    hop_len = max(1, int(sr * hop_ms / 1000))
    frame_len = max(1, int(sr * frame_ms / 1000))
    sample_mask = np.zeros(x.size, dtype=bool)
    for idx in np.flatnonzero(mask):
        start = idx * hop_len
        end = min(x.size, start + frame_len)
        sample_mask[start:end] = True

    return x[sample_mask].astype(np.float32), mask, speech_ratio


def validate_enrollment_audio(
    wav: np.ndarray,
    sr: int = 16000,
    min_voiced_sec: float = 2.0,
    clip_threshold: float = 0.995,
    max_clip_ratio: float = 0.02,
) -> dict[str, Any]:
    """Picovoice Eagle-inspired enrollment quality gate."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    total_sec = float(x.size / sr) if sr > 0 else 0.0
    if x.size == 0:
        return {
            "status": "TOO_SHORT",
            "total_sec": 0.0,
            "voiced_sec": 0.0,
            "speech_ratio": 0.0,
            "rms_db": -120.0,
            "snr_proxy_db": 0.0,
            "peak_abs": 0.0,
            "message": "No audio samples received.",
        }

    peak_abs = float(np.max(np.abs(x)))
    clip_ratio = float(np.mean(np.abs(x) >= clip_threshold))
    rms_db = compute_rms_db(x)

    voiced_wav, mask, speech_ratio = extract_voiced_audio(x, sr=sr)
    voiced_sec = float(voiced_wav.size / sr)

    # Rough SNR proxy from frame energy percentiles
    frame_len = max(1, int(sr * 0.025))
    hop_len = max(1, int(sr * 0.010))
    if x.size >= frame_len:
        n_frames = 1 + (x.size - frame_len) // hop_len
        strides = (x.strides[0] * hop_len, x.strides[0])
        frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, frame_len), strides=strides)
        fdb = 10.0 * np.log10(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)
        snr_proxy_db = float(max(0.0, np.percentile(fdb, 90) - np.percentile(fdb, 10)))
    else:
        snr_proxy_db = 0.0

    if clip_ratio > max_clip_ratio:
        status = "CLIPPING"
        message = (
            f"Audio is heavily clipped ({clip_ratio * 100:.1f}% samples). Lower mic gain and retry."
        )
    elif voiced_sec < min_voiced_sec and speech_ratio < 0.20 and total_sec >= min_voiced_sec:
        status = "LOW_SPEECH"
        message = (
            f"Insufficient speech detected ({voiced_sec:.1f}s voiced, {speech_ratio * 100:.0f}%). "
            "Speak clearly closer to the microphone."
        )
    elif voiced_sec < min_voiced_sec:
        status = "TOO_SHORT"
        message = (
            f"Need at least {min_voiced_sec:.1f}s of voiced speech (got {voiced_sec:.1f}s)."
        )
    elif speech_ratio < 0.20:
        status = "LOW_SPEECH"
        message = (
            f"Too much silence/background noise ({speech_ratio * 100:.0f}% speech). "
            "Record in a quieter spot."
        )
    else:
        status = "AUDIO_OK"
        message = f"Enrollment audio accepted ({voiced_sec:.1f}s voiced speech)."

    return {
        "status": status,
        "total_sec": round(total_sec, 3),
        "voiced_sec": round(voiced_sec, 3),
        "speech_ratio": round(speech_ratio, 3),
        "rms_db": round(rms_db, 2),
        "snr_proxy_db": round(snr_proxy_db, 2),
        "peak_abs": round(peak_abs, 4),
        "message": message,
        "vad_active_frames": int(np.sum(mask)),
    }


def compute_waveform_peaks(wav: np.ndarray, n_bars: int = 120) -> list[float]:
    """Downsample waveform to normalized absolute amplitude peaks for UI rendering."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0 or n_bars <= 0:
        return [0.0] * max(n_bars, 0)
    chunks = np.array_split(np.abs(x), n_bars)
    peaks = np.array([float(c.max()) if c.size > 0 else 0.0 for c in chunks], dtype=np.float32)
    max_peak = float(peaks.max())
    if max_peak > 1e-6:
        peaks = peaks / max_peak
    return [round(float(v), 4) for v in peaks]
