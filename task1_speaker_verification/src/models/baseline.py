"""Tier 1: Classical MFCC utterance-statistics + Logistic Regression pair verifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.audio.features import extract_mfcc_np, extract_utterance_stats
from src.models.base import SpeakerVerifierModel, cosine_score_01, l2_normalize


def build_pair_features(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Symmetric pair representation: [|u - v|, u * v, cos(u, v)] -> 961 dims."""
    u_n = l2_normalize(u)
    v_n = l2_normalize(v)
    dot = float(np.clip(np.dot(u_n, v_n), -1.0, 1.0))
    return np.concatenate([np.abs(u_n - v_n), u_n * v_n, np.array([dot], dtype=np.float32)], axis=0)


class ClassicalMFCCVerifier(SpeakerVerifierModel):
    """Baseline verifier using 480-dim MFCC stats + scaled LogisticRegression."""

    model_id = "classical_baseline"
    label = "Classical MFCC (Baseline)"
    description = "40 MFCC+Δ+ΔΔ stats (480-dim) with pairwise Logistic Regression."
    default_threshold = 0.50

    def __init__(self, classifier: Pipeline | None = None, threshold: float = 0.50) -> None:
        self.classifier = classifier
        self.default_threshold = float(threshold)

    def embed(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        mfcc_120 = extract_mfcc_np(wav, sr=sr, use_vad=True, preprocess=True)
        return l2_normalize(extract_utterance_stats(mfcc_120))

    def score(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        if self.classifier is None:
            return cosine_score_01(emb1, emb2)
        feat = build_pair_features(emb1, emb2).reshape(1, -1)
        prob = float(self.classifier.predict_proba(feat)[0, 1])
        return float(np.clip(prob, 0.0, 1.0))

    def fit_pairs(self, emb_a: np.ndarray, emb_b: np.ndarray, labels: np.ndarray) -> None:
        """Fit scaler + LogisticRegression on balanced training utterance pairs."""
        feats = np.stack(
            [build_pair_features(u, v) for u, v in zip(emb_a, emb_b)],
            axis=0,
        )
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(alpha=2.0, max_iter=1000, random_state=42)),
            ]
        )
        pipe.fit(feats, np.asarray(labels, dtype=np.int64))
        self.classifier = pipe

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"classifier": self.classifier, "threshold": self.default_threshold},
            str(p),
        )

    @classmethod
    def load(cls, path: str | Path, threshold: float | None = None) -> ClassicalMFCCVerifier:
        payload = joblib.load(str(path))
        clf = payload["classifier"]
        thr = float(threshold if threshold is not None else payload.get("threshold", 0.50))
        return cls(classifier=clf, threshold=thr)
