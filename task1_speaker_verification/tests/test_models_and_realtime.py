"""Unit tests for speaker-disjoint manifests, 3-tier models, and real-time engine."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from src.config import resolve_path
from src.models.base import SpeakerVerifierModel, cosine_score_01, l2_normalize
from src.models.baseline import ClassicalMFCCVerifier, build_pair_features
from src.models.tdnn import AAMSoftmaxLoss, MFCCSpeakerTDNN
from src.realtime.engine import RealtimeVerificationSession


class _DummyEmbedModel(SpeakerVerifierModel):
    model_id = "dummy"
    label = "Dummy"
    description = "Deterministic test verifier."
    default_threshold = 0.70

    def embed(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        del sr
        mean_abs = float(np.mean(np.abs(wav)))
        # Map amplitude level cleanly to orthogonal directions for deterministic state tests
        if mean_abs > 0.25:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def score(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        return cosine_score_01(emb1, emb2)


def test_speaker_disjoint_manifests_if_present() -> None:
    manifest_dir = resolve_path("data/manifests")
    req = ["train_manifest.csv", "val_manifest.csv", "val_trials.csv", "test_trials.csv"]
    if not all((manifest_dir / f).exists() for f in req):
        return

    def _speakers(path: Path, col: str) -> set[str]:
        with path.open("r", encoding="utf-8") as f:
            return {row[col] for row in csv.DictReader(f)}

    train_spks = _speakers(manifest_dir / "train_manifest.csv", "speaker_id")
    val_spks = _speakers(manifest_dir / "val_manifest.csv", "speaker_id")
    test_spks = _speakers(manifest_dir / "test_trials.csv", "enroll_speaker") | _speakers(
        manifest_dir / "test_trials.csv", "test_speaker"
    )
    assert train_spks.isdisjoint(val_spks)
    assert train_spks.isdisjoint(test_spks)
    assert val_spks.isdisjoint(test_spks)


def test_tdnn_forward_and_aam_softmax() -> None:
    net = MFCCSpeakerTDNN(in_channels=120, channels=128, embed_dim=64, attn_dim=64).eval()
    x = torch.randn(4, 120, 200)
    emb = net(x)
    assert emb.shape == (4, 64)
    norms = torch.norm(emb, p=2, dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-4)

    loss_fn = AAMSoftmaxLoss(embed_dim=64, num_classes=10, margin=0.2, scale=30.0)
    labels = torch.tensor([0, 3, 7, 9])
    loss, logits = loss_fn(emb, labels)
    assert torch.isfinite(loss)
    assert logits.shape == (4, 10)


def test_classical_baseline_fit_and_score() -> None:
    rng = np.random.default_rng(1)
    emb_a = np.stack([l2_normalize(rng.normal(size=480)) for _ in range(40)])
    emb_b_pos = np.stack([l2_normalize(e + 0.05 * rng.normal(size=480)) for e in emb_a[:20]])
    emb_b_neg = np.stack([l2_normalize(rng.normal(size=480)) for _ in range(20)])
    emb_b = np.concatenate([emb_b_pos, emb_b_neg], axis=0)
    labels = np.array([1] * 20 + [0] * 20)

    feat = build_pair_features(emb_a[0], emb_b[0])
    assert feat.shape == (961,)

    model = ClassicalMFCCVerifier()
    model.fit_pairs(emb_a, emb_b, labels)
    s_pos = model.score(emb_a[0], emb_b_pos[0])
    s_neg = model.score(emb_a[0], emb_b_neg[0])
    assert 0.0 <= s_pos <= 1.0
    assert 0.0 <= s_neg <= 1.0
    assert s_pos > s_neg


def test_realtime_engine_silence_target_nontarget() -> None:
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    target_sig = (0.45 * np.sin(2 * np.pi * 160 * t)).astype(np.float32)
    other_sig = (0.15 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    silence = np.zeros(2 * sr, dtype=np.float32)

    model = _DummyEmbedModel()
    ref_emb = model.embed(target_sig, sr=sr)
    session = RealtimeVerificationSession(
        model=model,
        target_embedding=ref_emb,
        threshold=0.70,
        sr=sr,
        window_sec=2.0,
        min_window_sec=1.0,
        hop_sec=0.5,
        ema_alpha=0.8,
        hysteresis=0.02,
    )

    sil_events = session.push_chunk(silence)
    assert len(sil_events) >= 2
    assert all(e["decision"] == "SILENCE" for e in sil_events)

    tgt_events = session.push_chunk(target_sig)
    assert tgt_events[-1]["decision"] == "TARGET"
    assert tgt_events[-1]["smoothed_score"] > 0.85

    oth_events = session.push_chunk(other_sig)
    assert oth_events[-1]["decision"] == "NON_TARGET"
