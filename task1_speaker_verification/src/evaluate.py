"""Evaluate all 3 speaker verification tiers on strictly unseen test_trials.csv
and generate metrics.json + 4 crisp engineering visualizations.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.audio.features import extract_mfcc_np
from src.audio.preprocess import compute_vad_mask, load_audio, preprocess_waveform
from src.config import load_config, resolve_path
from src.models.registry import ModelRegistry
from src.models.tdnn import CustomTDNNVerifier

PALETTE = {
    "custom_tdnn": "#141412",
    "classical_baseline": "#78716C",
    "pretrained_onnx": "#15803D",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) * 0.5)
    thr = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 0.5
    return eer, thr


def measure_latency_ms(model: Any, sample_wav: np.ndarray, sr: int = 16000, runs: int = 15) -> float:
    """Measure average inference latency for a 2.0-second real-time chunk."""
    chunk = sample_wav[: int(2.0 * sr)]
    if chunk.size < int(2.0 * sr):
        chunk = np.pad(chunk, (0, int(2.0 * sr) - chunk.size))
    # Warm-up
    e_ref = model.embed(chunk, sr=sr)
    _ = model.score(e_ref, e_ref)
    t0 = time.perf_counter()
    for _ in range(runs):
        e = model.embed(chunk, sr=sr)
        _ = model.score(e_ref, e)
    return float((time.perf_counter() - t0) * 1000.0 / runs)


def generate_figures(
    results: dict[str, dict[str, Any]],
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    score_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    sample_wav: np.ndarray,
    sr: int,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAF9F6",
            "axes.edgecolor": "#DFDFD9",
            "axes.labelcolor": "#141412",
            "text.color": "#141412",
            "xtick.color": "#5C5C56",
            "ytick.color": "#5C5C56",
            "grid.color": "#E7E5E0",
            "font.size": 10,
        }
    )

    # 1. ROC comparison
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)
    for mid, (fpr, tpr, auc) in roc_data.items():
        label = results[mid]["label"]
        eer = results[mid]["eer_percent"]
        ax.plot(
            fpr * 100,
            tpr * 100,
            lw=2.2,
            color=PALETTE.get(mid, "#141412"),
            label=f"{label} (AUC={auc:.4f}, EER={eer:.2f}%)",
        )
    ax.plot([0, 100], [0, 100], "--", color="#A8A29E", lw=1.0, label="Random Chance")
    ax.set_xlabel("False Acceptance Rate (%)")
    ax.set_ylabel("True Acceptance Rate (%)")
    ax.set_title("ROC Curve — Unseen Test Speakers (LibriSpeech test-clean, n=2,000)")
    ax.set_xlim(-1, 50)
    ax.set_ylim(50, 101)
    ax.grid(True, linestyle="-", linewidth=0.7)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#DFDFD9")
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Score distributions
    n_models = len(score_data)
    fig, axes = plt.subplots(1, n_models, figsize=(4.8 * n_models, 4.0), dpi=150)
    if n_models == 1:
        axes = [axes]
    for ax, (mid, (y, s, thr)) in zip(axes, score_data.items()):
        pos = s[y == 1]
        neg = s[y == 0]
        ax.hist(neg, bins=32, alpha=0.65, color="#B91C1C", density=True, label="Non-Target")
        ax.hist(pos, bins=32, alpha=0.65, color="#15803D", density=True, label="Target")
        ax.axvline(thr, color="#141412", ls="--", lw=1.8, label=f"Threshold ({thr:.2f})")
        ax.set_title(results[mid]["label"], fontsize=10, fontweight="bold")
        ax.set_xlabel("Similarity Score [0, 1]")
        ax.set_ylabel("Density")
        ax.grid(True, axis="y", linewidth=0.6)
        ax.legend(fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#DFDFD9")
    fig.suptitle("Target vs. Non-Target Score Distributions (Unseen Test Trials)", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "score_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion matrices
    fig, axes = plt.subplots(1, n_models, figsize=(4.3 * n_models, 3.8), dpi=150)
    if n_models == 1:
        axes = [axes]
    for ax, (mid, _) in zip(axes, score_data.items()):
        cm = np.array(results[mid]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Greys",
            cbar=False,
            xticklabels=["Non-Target", "Target"],
            yticklabels=["Non-Target", "Target"],
            linewidths=0.8,
            linecolor="#DFDFD9",
            ax=ax,
        )
        ax.set_title(
            f"{results[mid]['label']}\nAcc={results[mid]['accuracy'] * 100:.1f}% | F1={results[mid]['f1']:.3f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 4. MFCC & VAD inspection figure
    prep = preprocess_waveform(sample_wav[: int(5.0 * sr)], sr=sr)
    mask = compute_vad_mask(prep, sr=sr)
    mfcc_120 = extract_mfcc_np(sample_wav[: int(5.0 * sr)], sr=sr, use_vad=False, preprocess=True)
    t_axis = np.arange(prep.size) / sr
    vad_t = np.linspace(0, prep.size / sr, mask.size) if mask.size > 0 else np.array([0.0])

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.2), dpi=150, sharex=False)
    axes[0].plot(t_axis, prep, color="#141412", lw=0.6)
    if mask.size > 0:
        axes[0].fill_between(
            vad_t, -0.95, 0.95, where=mask, color="#15803D", alpha=0.14, label="VAD Active Speech"
        )
        axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title("Preprocessed Waveform (16 kHz, Pre-emphasis, -25 dBFS) + VAD Mask")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, t_axis[-1] if t_axis.size else 1.0)
    axes[0].grid(True, linewidth=0.5)

    im1 = axes[1].imshow(mfcc_120[:40], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
    axes[1].set_title("40 Static MFCCs (CMVN Normalized)")
    axes[1].set_ylabel("Coeff")
    fig.colorbar(im1, ax=axes[1], pad=0.01)

    im2 = axes[2].imshow(mfcc_120[40:80], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
    axes[2].set_title("40 First-Order Delta (Δ) MFCCs")
    axes[2].set_ylabel("Coeff")
    axes[2].set_xlabel("Frame Index (10 ms hop)")
    fig.colorbar(im2, ax=axes[2], pad=0.01)

    fig.tight_layout()
    fig.savefig(figures_dir / "mfcc_feature_inspection.png", dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    sr = int(cfg["audio"]["sample_rate"])
    manifest_dir = resolve_path(cfg["dataset"]["manifest_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    test_trials = read_csv(manifest_dir / "test_trials.csv")
    test_paths = sorted({r["enroll_path"] for r in test_trials} | {r["test_path"] for r in test_trials})
    print(f"[eval] Loading {len(test_paths)} unique utterances for {len(test_trials)} unseen test trials...")
    wav_cache = {p: load_audio(resolve_path(p), target_sr=sr) for p in tqdm(test_paths, desc="Load test audio")}
    sample_wav = wav_cache[test_paths[0]]

    registry = ModelRegistry()
    registry.load_all(include_pretrained=True)

    results: dict[str, dict[str, Any]] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    score_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    y_true = np.array([int(r["label"]) for r in test_trials], dtype=np.int64)

    for mid in ["classical_baseline", "custom_tdnn", "pretrained_onnx"]:
        if mid not in registry.models:
            print(f"[skip] {mid} not loaded.")
            continue
        model = registry.models[mid]
        thr = float(model.default_threshold)
        print(f"\n[eval] Scoring {model.label} (threshold={thr:.4f})...")

        emb_cache: dict[str, np.ndarray] = {}
        for p in tqdm(test_paths, desc=f"Embed {mid}"):
            emb_cache[p] = model.embed(wav_cache[p], sr=sr)

        scores = np.array(
            [model.score(emb_cache[r["enroll_path"]], emb_cache[r["test_path"]]) for r in test_trials],
            dtype=np.float32,
        )
        preds = (scores >= thr).astype(np.int64)

        acc = float(accuracy_score(y_true, preds))
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        auc = float(roc_auc_score(y_true, scores))
        eer, _ = compute_eer(y_true, scores)
        fpr, tpr, _ = roc_curve(y_true, scores, pos_label=1)
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        far = fp / max(1, tn + fp)
        frr = fn / max(1, tp + fn)

        lat_cpu = None
        lat_gpu = None
        if mid == "custom_tdnn" and torch.cuda.is_available():
            lat_gpu = measure_latency_ms(model, sample_wav, sr=sr)
            cpu_model = CustomTDNNVerifier.load(
                resolve_path("checkpoints/mfcc_tdnn.pt"), device="cpu", threshold=thr
            )
            lat_cpu = measure_latency_ms(cpu_model, sample_wav, sr=sr)
        else:
            lat_cpu = measure_latency_ms(model, sample_wav, sr=sr)

        rtf = (lat_cpu / 2000.0) if lat_cpu is not None else 0.0

        results[mid] = {
            "id": mid,
            "label": model.label,
            "description": model.description,
            "threshold": round(thr, 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "eer_percent": round(eer * 100.0, 3),
            "far_percent": round(far * 100.0, 3),
            "frr_percent": round(frr * 100.0, 3),
            "confusion_matrix": cm.tolist(),
            "avg_latency_ms_cpu": round(lat_cpu, 2) if lat_cpu is not None else None,
            "avg_latency_ms_gpu": round(lat_gpu, 2) if lat_gpu is not None else None,
            "rtf_cpu": round(rtf, 5),
        }
        roc_data[mid] = (fpr, tpr, auc)
        score_data[mid] = (y_true, scores, thr)
        print(
            f"  Acc={acc * 100:.2f}% | P={prec:.4f} | R={rec:.4f} | F1={f1:.4f} | "
            f"AUC={auc:.4f} | EER={eer * 100:.2f}% | CPU={lat_cpu:.1f}ms | GPU={lat_gpu}"
        )

    generate_figures(results, roc_data, score_data, sample_wav, sr, figures_dir)

    train_hist_path = resolve_path("reports/training_history.json")
    training_history = (
        json.loads(train_hist_path.read_text(encoding="utf-8")) if train_hist_path.exists() else []
    )

    payload = {
        "dataset": {
            "name": "LibriSpeech",
            "train_split": "train-clean-100 (speaker-disjoint train/val)",
            "eval_split": "test-clean (40 strictly unseen speakers)",
            "num_test_trials": len(test_trials),
            "positive_trials": int(np.sum(y_true == 1)),
            "negative_trials": int(np.sum(y_true == 0)),
        },
        "models": results,
        "training_history": training_history,
        "figures": [
            "roc_comparison.png",
            "score_distributions.png",
            "confusion_matrices.png",
            "mfcc_feature_inspection.png",
        ],
    }

    metrics_file = resolve_path(cfg["paths"]["metrics_file"])
    metrics_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[done] Saved metrics -> {metrics_file} and 4 figures -> {figures_dir}")


if __name__ == "__main__":
    main()
