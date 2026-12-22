"""Unit tests for audio preprocessing, VAD, quality gate, and feature extraction."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf
import torch

from src.audio.augment import SpecAugment, augment_waveform
from src.audio.features import (
    MFCCExtractor,
    extract_kaldi_fbank,
    extract_kaldi_fbank_pure,
    extract_mfcc_np,
    extract_mfcc_np_pure,
    extract_utterance_stats,
)
from src.audio.preprocess import (
    compute_vad_mask,
    compute_waveform_peaks,
    extract_voiced_audio,
    load_audio,
    preprocess_waveform,
    validate_enrollment_audio,
)


def _make_speech_like_signal(duration_sec: float = 3.0, sr: int = 16000) -> np.ndarray:
    """Create a voiced harmonic signal with syllabic amplitude modulation."""
    t = np.linspace(0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    f0 = 150.0
    carrier = (
        0.5 * np.sin(2 * np.pi * f0 * t)
        + 0.3 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
    )
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    return (0.3 * carrier * envelope).astype(np.float32)


def test_load_audio_resamples_stereo_to_16k_mono() -> None:
    sr_in = 32000
    t = np.linspace(0, 1.0, sr_in, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr_in, format="WAV")
    out = load_audio(buf.getvalue(), target_sr=16000)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert abs(out.size - 16000) <= 2


def test_preprocess_waveform_removes_dc_and_normalizes() -> None:
    sig = _make_speech_like_signal(2.0) + 0.25
    out = preprocess_waveform(sig, sr=16000)
    assert abs(float(np.mean(out))) < 0.01
    assert float(np.max(np.abs(out))) <= 0.991
    assert out.dtype == np.float32


def test_vad_rejects_silence_and_accepts_voiced_signal() -> None:
    silence = np.zeros(16000 * 2, dtype=np.float32)
    sil_mask = compute_vad_mask(silence, sr=16000)
    assert not np.any(sil_mask)
    voiced_sil, _, ratio_sil = extract_voiced_audio(silence, sr=16000)
    assert voiced_sil.size == 0
    assert ratio_sil == 0.0

    speech = _make_speech_like_signal(2.5)
    mask = compute_vad_mask(speech, sr=16000)
    assert np.mean(mask) > 0.5


def test_validate_enrollment_audio_states() -> None:
    short = _make_speech_like_signal(0.8)
    assert validate_enrollment_audio(short, sr=16000)["status"] == "TOO_SHORT"

    silence = np.zeros(16000 * 3, dtype=np.float32)
    assert validate_enrollment_audio(silence, sr=16000)["status"] == "LOW_SPEECH"

    clipped = np.clip(_make_speech_like_signal(3.0) * 10.0, -1.0, 1.0)
    assert validate_enrollment_audio(clipped, sr=16000)["status"] == "CLIPPING"

    good = _make_speech_like_signal(3.5)
    rep = validate_enrollment_audio(good, sr=16000)
    assert rep["status"] == "AUDIO_OK"
    assert rep["voiced_sec"] >= 2.0


def test_mfcc_extractor_shape_and_cmvn() -> None:
    sig = _make_speech_like_signal(2.0)
    feats = extract_mfcc_np(sig, sr=16000)
    assert feats.shape[0] == 120
    assert feats.shape[1] > 50
    # Per-utterance CMVN should center each channel near zero mean
    assert np.allclose(feats.mean(axis=1), 0.0, atol=1e-4)

    stats = extract_utterance_stats(feats)
    assert stats.shape == (480,)
    assert np.isclose(np.linalg.norm(stats), 1.0, atol=1e-4)

    # Batch GPU/CPU module parity
    ext = MFCCExtractor().eval()
    batch = torch.from_numpy(np.stack([sig, sig], axis=0))
    out = ext(batch)
    assert out.shape[0] == 2 and out.shape[1] == 120


def test_kaldi_fbank_shape_and_cmn() -> None:
    sig = _make_speech_like_signal(2.0)
    fbank = extract_kaldi_fbank(sig, sr=16000, num_mel_bins=80)
    assert fbank.ndim == 2
    assert fbank.shape[1] == 80
    assert fbank.shape[0] > 150
    assert np.allclose(fbank.mean(axis=0), 0.0, atol=1e-4)


def test_augment_and_peaks() -> None:
    sig = _make_speech_like_signal(2.0)
    aug = augment_waveform(sig, rng=np.random.default_rng(7), noise_prob=1.0, gain_prob=1.0)
    assert aug.shape == sig.shape
    assert not np.allclose(aug, sig)

    spec = SpecAugment()
    spec.train()
    x = torch.randn(2, 120, 100)
    y = spec(x)
    assert y.shape == x.shape

    peaks = compute_waveform_peaks(sig, n_bars=60)
    assert len(peaks) == 60
    assert 0.0 <= min(peaks) <= max(peaks) <= 1.0


def test_pure_numpy_extractors_match_torchaudio() -> None:
    sig = _make_speech_like_signal(2.0)
    f_torch = extract_mfcc_np(sig, sr=16000, use_vad=False, preprocess=False)
    f_pure = extract_mfcc_np_pure(sig, sr=16000)
    assert f_pure.shape == f_torch.shape
    corr = float(np.corrcoef(f_torch.ravel(), f_pure.ravel())[0, 1])
    assert corr > 0.999

    kb_torch = extract_kaldi_fbank(sig, sr=16000, num_mel_bins=80)
    kb_pure = extract_kaldi_fbank_pure(sig, sr=16000, num_mel_bins=80)
    assert kb_pure.shape == kb_torch.shape
    assert np.allclose(kb_pure.mean(axis=0), 0.0, atol=1e-4)
