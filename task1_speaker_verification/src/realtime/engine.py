"""Stateful ring-buffer engine with VAD silence gating, EMA smoothing & hysteresis."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.audio.preprocess import compute_rms_db, extract_voiced_audio
from src.models.base import SpeakerVerifierModel


class RealtimeVerificationSession:
    """Processes streaming 16 kHz mono float32 PCM chunks against an enrolled embedding."""

    def __init__(
        self,
        model: SpeakerVerifierModel,
        target_embedding: np.ndarray,
        threshold: float | None = None,
        sr: int = 16000,
        window_sec: float = 2.0,
        min_window_sec: float = 1.0,
        hop_sec: float = 0.5,
        ema_alpha: float = 0.45,
        hysteresis: float = 0.02,
        min_speech_ratio: float = 0.25,
        silence_rms_db: float = -45.0,
    ) -> None:
        self.model = model
        self.target_embedding = np.asarray(target_embedding, dtype=np.float32).reshape(-1)
        self.threshold = float(threshold if threshold is not None else model.default_threshold)
        self.sr = int(sr)
        self.window_samples = max(1, int(window_sec * sr))
        self.min_window_samples = max(1, int(min_window_sec * sr))
        self.hop_samples = max(1, int(hop_sec * sr))
        self.ema_alpha = float(ema_alpha)
        self.hysteresis = float(hysteresis)
        self.min_speech_ratio = float(min_speech_ratio)
        self.silence_rms_db = float(silence_rms_db)

        self._buffer = np.zeros(self.window_samples, dtype=np.float32)
        self._filled = 0
        self._since_last_eval = 0
        self._total_samples = 0
        self._ema_score: float | None = None
        self._last_speech_state: str = "SILENCE"

    def reset(self) -> None:
        self._buffer.fill(0.0)
        self._filled = 0
        self._since_last_eval = 0
        self._total_samples = 0
        self._ema_score = None
        self._last_speech_state = "SILENCE"

    def _append(self, samples: np.ndarray) -> None:
        n = samples.size
        if n == 0:
            return
        if n >= self.window_samples:
            self._buffer[:] = samples[-self.window_samples :]
            self._filled = self.window_samples
        else:
            shift = self.window_samples - n
            self._buffer[:shift] = self._buffer[n:]
            self._buffer[shift:] = samples
            self._filled = min(self.window_samples, self._filled + n)
        self._total_samples += n
        self._since_last_eval += n

    def _evaluate_window(self) -> dict[str, Any]:
        window = self._buffer[-self._filled :].copy()
        rms_db = compute_rms_db(window)
        voiced, _, speech_ratio = extract_voiced_audio(window, sr=self.sr)
        ts = round(self._total_samples / self.sr, 3)

        if rms_db < self.silence_rms_db or speech_ratio < self.min_speech_ratio or voiced.size < int(0.25 * self.sr):
            return {
                "timestamp_sec": ts,
                "decision": "SILENCE",
                "raw_score": 0.0,
                "smoothed_score": round(float(self._ema_score), 4) if self._ema_score is not None else 0.0,
                "threshold": round(self.threshold, 4),
                "speech_ratio": round(speech_ratio, 3),
                "rms_db": round(rms_db, 2),
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()
        emb = self.model.embed(window, sr=self.sr)
        raw_score = float(self.model.score(self.target_embedding, emb))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if self._ema_score is None:
            self._ema_score = raw_score
        else:
            self._ema_score = self.ema_alpha * raw_score + (1.0 - self.ema_alpha) * self._ema_score

        # Hysteresis prevents decision flickering right on top of the threshold
        if self._last_speech_state == "TARGET":
            decision = "TARGET" if self._ema_score >= (self.threshold - self.hysteresis) else "NON_TARGET"
        elif self._last_speech_state == "NON_TARGET":
            decision = "TARGET" if self._ema_score >= (self.threshold + self.hysteresis) else "NON_TARGET"
        else:
            decision = "TARGET" if self._ema_score >= self.threshold else "NON_TARGET"

        self._last_speech_state = decision
        return {
            "timestamp_sec": ts,
            "decision": decision,
            "raw_score": round(raw_score, 4),
            "smoothed_score": round(float(self._ema_score), 4),
            "threshold": round(self.threshold, 4),
            "speech_ratio": round(speech_ratio, 3),
            "rms_db": round(rms_db, 2),
            "latency_ms": round(latency_ms, 2),
        }

    def push_chunk(self, pcm_float32: np.ndarray) -> list[dict[str, Any]]:
        """Push arbitrary-length 16 kHz mono float32 PCM and emit any triggered evaluations."""
        x = np.asarray(pcm_float32, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []

        events: list[dict[str, Any]] = []
        cursor = 0
        while cursor < x.size:
            need = max(1, self.hop_samples - self._since_last_eval)
            take = min(need, x.size - cursor)
            self._append(x[cursor : cursor + take])
            cursor += take
            if self._filled >= self.min_window_samples and self._since_last_eval >= self.hop_samples:
                self._since_last_eval = 0
                events.append(self._evaluate_window())
        return events

    def flush(self) -> dict[str, Any] | None:
        """Force evaluation on remaining buffered audio (useful for short clips)."""
        if self._filled < int(0.35 * self.sr):
            return None
        return self._evaluate_window()
