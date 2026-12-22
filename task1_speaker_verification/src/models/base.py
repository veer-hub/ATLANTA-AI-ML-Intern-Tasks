"""Common abstract interface for all speaker verification model tiers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D embedding vector."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        v = v / norm
    return v.astype(np.float32)


def cosine_score_01(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Cosine similarity rescaled from [-1, 1] to [0, 1] (WeSpeaker convention)."""
    e1 = l2_normalize(emb1)
    e2 = l2_normalize(emb2)
    cos = float(np.clip(np.dot(e1, e2), -1.0, 1.0))
    return float((cos + 1.0) * 0.5)


class SpeakerVerifierModel(ABC):
    """Unified interface shared across Classical, Custom TDNN, and Pretrained ONNX tiers."""

    model_id: str
    label: str
    description: str
    default_threshold: float = 0.70

    @abstractmethod
    def embed(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Compute a 1D L2-normalized speaker embedding from mono float32 waveform."""

    @abstractmethod
    def score(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Return normalized verification similarity score in [0.0, 1.0]."""
