"""Train Tier 1 (Classical MFCC) and Tier 2 (Custom PyTorch MFCC-TDNN) models,
download Tier 3 (Pretrained WeSpeaker ONNX), and calibrate thresholds on val_trials.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.audio.augment import SpecAugment, augment_waveform
from src.audio.features import MFCCExtractor, extract_mfcc_np, extract_utterance_stats
from src.audio.preprocess import extract_voiced_audio, load_audio, preprocess_waveform
from src.config import load_config, resolve_path
from src.models.base import cosine_score_01, l2_normalize
from src.models.baseline import ClassicalMFCCVerifier
from src.models.pretrained_onnx import PretrainedONNXVerifier
from src.models.tdnn import AAMSoftmaxLoss, CustomTDNNVerifier, MFCCSpeakerTDNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return (eer_fraction, eer_threshold)."""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) * 0.5)
    thr = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 0.5
    return eer, thr


def calibrate_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    """Select threshold balancing F1 and EER on validation trials.

    Returns (best_threshold, val_f1, val_eer_pct).
    """
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    eer, eer_thr = compute_eer(y, s)

    grid = np.linspace(max(0.05, float(s.min())), min(0.95, float(s.max())), 181)
    best_thr = eer_thr
    best_f1 = -1.0
    for thr in grid:
        preds = (s >= thr).astype(np.int64)
        f1 = float(f1_score(y, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    return round(best_thr, 4), round(best_f1, 4), round(eer * 100.0, 3)


def _load_voiced_clip(rel_path: str, sr: int = 16000) -> np.ndarray:
    abs_path = resolve_path(rel_path)
    wav = load_audio(abs_path, target_sr=sr)
    wav = preprocess_waveform(wav, sr=sr)
    voiced, _, _ = extract_voiced_audio(wav, sr=sr)
    if voiced.size >= int(0.8 * sr):
        return voiced
    return wav


class InMemorySpeakerDataset(Dataset):
    """Fast in-memory voiced-audio dataset with random cropping and augmentation."""

    def __init__(
        self,
        clips: list[np.ndarray],
        labels: list[int],
        crop_samples: int = 48000,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.clips = clips
        self.labels = labels
        self.crop_samples = crop_samples
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        wav = self.clips[idx]
        if wav.size >= self.crop_samples:
            start = int(self.rng.integers(0, wav.size - self.crop_samples + 1))
            crop = wav[start : start + self.crop_samples].copy()
        else:
            # Tile short voiced clips to fill crop window
            reps = (self.crop_samples // max(wav.size, 1)) + 1
            crop = np.tile(wav, reps)[: self.crop_samples].copy()

        if self.augment:
            crop = augment_waveform(crop, rng=self.rng, noise_prob=0.6, gain_prob=0.5)
        return crop.astype(np.float32), self.labels[idx]


def train_classical_baseline(
    train_rows: list[dict[str, str]],
    val_trials: list[dict[str, str]],
    cfg: dict,
    checkpoints_dir: Path,
) -> tuple[ClassicalMFCCVerifier, float]:
    print("\n=== [Tier 1] Training Classical MFCC + LogisticRegression Baseline ===")
    t0 = time.perf_counter()
    sr = int(cfg["audio"]["sample_rate"])
    rng = random.Random(int(cfg["training"]["seed"]))

    # Cap embeddings for ultra-fast CPU baseline training while covering all speakers
    spk_to_paths: dict[str, list[str]] = {}
    for row in train_rows:
        spk_to_paths.setdefault(row["speaker_id"], []).append(row["path"])

    unique_train_paths: list[str] = []
    selected_spk_paths: dict[str, list[str]] = {}
    for spk, paths in spk_to_paths.items():
        subset = paths[:16]
        selected_spk_paths[spk] = subset
        unique_train_paths.extend(subset)

    def _compute_stat_emb(rel_path: str) -> tuple[str, np.ndarray]:
        wav = load_audio(resolve_path(rel_path), target_sr=sr)
        mfcc_120 = extract_mfcc_np(wav, sr=sr, use_vad=True, preprocess=True)
        return rel_path, l2_normalize(extract_utterance_stats(mfcc_120))

    emb_cache: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for rel_p, emb in tqdm(
            ex.map(_compute_stat_emb, unique_train_paths),
            total=len(unique_train_paths),
            desc="Tier 1 MFCC stats",
        ):
            emb_cache[rel_p] = emb

    # Build balanced training pairs
    n_pairs = int(cfg["training"]["baseline_pairs"])
    n_pos = n_pairs // 2
    spk_list = sorted(selected_spk_paths.keys())
    emb_a: list[np.ndarray] = []
    emb_b: list[np.ndarray] = []
    labels: list[int] = []

    for _ in range(n_pos):
        spk = rng.choice(spk_list)
        paths = selected_spk_paths[spk]
        if len(paths) < 2:
            continue
        p1, p2 = rng.sample(paths, 2)
        emb_a.append(emb_cache[p1])
        emb_b.append(emb_cache[p2])
        labels.append(1)

    while len(labels) < n_pairs:
        s1, s2 = rng.sample(spk_list, 2)
        p1 = rng.choice(selected_spk_paths[s1])
        p2 = rng.choice(selected_spk_paths[s2])
        emb_a.append(emb_cache[p1])
        emb_b.append(emb_cache[p2])
        labels.append(0)

    verifier = ClassicalMFCCVerifier()
    verifier.fit_pairs(np.stack(emb_a), np.stack(emb_b), np.array(labels))

    # Calibrate on val_trials
    val_paths = sorted({r["enroll_path"] for r in val_trials} | {r["test_path"] for r in val_trials})
    val_embs: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for rel_p, emb in tqdm(
            ex.map(_compute_stat_emb, val_paths),
            total=len(val_paths),
            desc="Tier 1 val embeds",
        ):
            val_embs[rel_p] = emb

    val_scores = np.array(
        [verifier.score(val_embs[r["enroll_path"]], val_embs[r["test_path"]]) for r in val_trials],
        dtype=np.float32,
    )
    val_labels = np.array([int(r["label"]) for r in val_trials], dtype=np.int64)
    best_thr, val_f1, val_eer = calibrate_threshold(val_labels, val_scores)
    verifier.default_threshold = best_thr

    save_path = checkpoints_dir / "classical_baseline.joblib"
    verifier.save(save_path)
    print(
        f"[Tier 1 done] {time.perf_counter() - t0:.1f}s | "
        f"val_EER={val_eer:.2f}% | val_F1={val_f1:.4f} | thr={best_thr:.4f} | saved={save_path}"
    )
    return verifier, best_thr


@torch.no_grad()
def eval_tdnn_on_trials(
    model: MFCCSpeakerTDNN,
    extractor: MFCCExtractor,
    val_audio: dict[str, np.ndarray],
    trials: list[dict[str, str]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    model.eval()
    emb_map: dict[str, np.ndarray] = {}
    for rel_p, wav in val_audio.items():
        if wav.size < 400:
            wav = np.pad(wav, (0, max(400 - wav.size, 0)))
        t = torch.from_numpy(wav).unsqueeze(0).to(device)
        feats = extractor(t)
        emb = model(feats).squeeze(0).cpu().numpy()
        emb_map[rel_p] = l2_normalize(emb)

    scores = np.array(
        [cosine_score_01(emb_map[r["enroll_path"]], emb_map[r["test_path"]]) for r in trials],
        dtype=np.float32,
    )
    labels = np.array([int(r["label"]) for r in trials], dtype=np.int64)
    thr, f1, eer_pct = calibrate_threshold(labels, scores)
    return scores, labels, thr, f1, eer_pct


def train_custom_tdnn(
    train_rows: list[dict[str, str]],
    val_trials: list[dict[str, str]],
    cfg: dict,
    checkpoints_dir: Path,
    epochs_override: int | None = None,
) -> tuple[CustomTDNNVerifier, float]:
    print("\n=== [Tier 2] Training Custom PyTorch MFCC-TDNN (AAM-Softmax) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    sr = int(cfg["audio"]["sample_rate"])
    crop_samples = int(float(cfg["model"]["crop_sec"]) * sr)
    epochs = int(epochs_override if epochs_override is not None else cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    eval_every = int(cfg["training"]["eval_every"])
    num_classes = len({int(r["speaker_idx"]) for r in train_rows})

    # Preload voiced float32 arrays in RAM for blazing fast RTX 3060 training (~1.5 GB RAM)
    print(f"[cache] Preloading {len(train_rows)} voiced training clips into RAM...")
    t_load = time.perf_counter()

    def _load_item(row: dict[str, str]) -> tuple[np.ndarray, int] | None:
        try:
            return _load_voiced_clip(row["path"], sr=sr), int(row["speaker_idx"])
        except Exception:
            return None

    clips: list[np.ndarray] = []
    labels: list[int] = []
    skipped_train = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in tqdm(ex.map(_load_item, train_rows), total=len(train_rows), desc="Load train audio"):
            if res is None:
                skipped_train += 1
                continue
            wav, lbl = res
            clips.append(wav)
            labels.append(lbl)
    print(f"[cache] Loaded {len(clips)} clips in {time.perf_counter() - t_load:.1f}s (skipped {skipped_train} unreadable)")

    val_paths = sorted({r["enroll_path"] for r in val_trials} | {r["test_path"] for r in val_trials})

    def _load_val_item(rp: str) -> tuple[str, np.ndarray] | None:
        try:
            return rp, _load_voiced_clip(rp, sr=sr)
        except Exception:
            return None

    val_audio: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in tqdm(ex.map(_load_val_item, val_paths), total=len(val_paths), desc="Load val audio"):
            if res is not None:
                val_audio[res[0]] = res[1]
    val_trials = [
        r for r in val_trials if r["enroll_path"] in val_audio and r["test_path"] in val_audio
    ]

    dataset = InMemorySpeakerDataset(
        clips=clips,
        labels=labels,
        crop_samples=crop_samples,
        augment=True,
        seed=int(cfg["training"]["seed"]),
    )
    # num_workers=0 avoids Windows spawn/pickling overhead for in-memory numpy arrays
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    model_cfg = {
        "in_channels": int(cfg["audio"]["n_mfcc"]) * 3,
        "channels": int(cfg["model"]["tdnn_channels"]),
        "embed_dim": int(cfg["model"]["embed_dim"]),
        "attn_dim": int(cfg["model"]["attn_dim"]),
    }
    model = MFCCSpeakerTDNN(**model_cfg).to(device)
    criterion = AAMSoftmaxLoss(
        embed_dim=model_cfg["embed_dim"],
        num_classes=num_classes,
        margin=float(cfg["model"]["aam_margin"]),
        scale=float(cfg["model"]["aam_scale"]),
    ).to(device)
    extractor = MFCCExtractor(
        sample_rate=sr,
        n_mfcc=int(cfg["audio"]["n_mfcc"]),
        n_fft=int(cfg["audio"]["n_fft"]),
        win_length=int(cfg["audio"]["win_length"]),
        hop_length=int(cfg["audio"]["hop_length"]),
        n_mels=int(cfg["audio"]["n_mels"]),
        f_min=float(cfg["audio"]["f_min"]),
        f_max=float(cfg["audio"]["f_max"]),
    ).to(device).eval()
    spec_aug = SpecAugment(freq_mask_param=10, time_mask_param=18, n_freq_masks=2, n_time_masks=2).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=lr,
        weight_decay=wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_eer = 100.0
    best_thr = 0.68
    best_f1 = 0.0
    ckpt_path = checkpoints_dir / "mfcc_tdnn.pt"
    history: list[dict[str, float]] = []

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] MFCCSpeakerTDNN params={n_params / 1e6:.2f}M | classes={num_classes} | epochs={epochs}")

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        spec_aug.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for wav_batch, y_batch in loader:
            wav_batch = wav_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                feats = extractor(wav_batch)
                feats = spec_aug(feats)

            with torch.amp.autocast("cuda", enabled=use_amp):
                embs = model(feats)
                loss, logits = criterion(embs, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * y_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == y_batch).sum().item())
            total += int(y_batch.size(0))

        scheduler.step()
        ep_loss = running_loss / max(1, total)
        ep_acc = correct / max(1, total)
        ep_time = time.perf_counter() - t_ep

        if epoch % eval_every == 0 or epoch == epochs or epoch == 1:
            _, _, thr, val_f1, val_eer = eval_tdnn_on_trials(
                model, extractor, val_audio, val_trials, device
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(ep_loss, 4),
                    "train_acc": round(ep_acc, 4),
                    "val_eer_pct": round(val_eer, 3),
                    "val_f1": round(val_f1, 4),
                    "val_thr": thr,
                }
            )
            marker = ""
            if val_eer < best_eer:
                best_eer = val_eer
                best_thr = thr
                best_f1 = val_f1
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_config": model_cfg,
                        "threshold": best_thr,
                        "epoch": epoch,
                        "val_eer_pct": best_eer,
                        "val_f1": best_f1,
                        "num_classes": num_classes,
                    },
                    str(ckpt_path),
                )
                marker = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{epochs} ({ep_time:.1f}s) | loss={ep_loss:.4f} | "
                f"spk_acc={ep_acc:.3f} | val_EER={val_eer:.2f}% | val_F1={val_f1:.4f} | "
                f"thr={thr:.3f}{marker}"
            )
        else:
            print(f"Epoch {epoch:02d}/{epochs} ({ep_time:.1f}s) | loss={ep_loss:.4f} | spk_acc={ep_acc:.3f}")

    # Save training history
    hist_path = resolve_path("reports/training_history.json")
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Export best model to ONNX for portability check
    best_verifier = CustomTDNNVerifier.load(ckpt_path, device="cpu", threshold=best_thr)
    try:
        onnx_path = checkpoints_dir / "mfcc_tdnn.onnx"
        dummy = torch.randn(1, model_cfg["in_channels"], 300)
        torch.onnx.export(
            best_verifier.model,
            dummy,
            str(onnx_path),
            input_names=["mfcc_features"],
            output_names=["speaker_embedding"],
            dynamic_axes={"mfcc_features": {0: "batch", 2: "frames"}, "speaker_embedding": {0: "batch"}},
            opset_version=17,
        )
        print(f"[export] Exported custom TDNN ONNX to {onnx_path}")
    except Exception as exc:
        print(f"[warn] ONNX export skipped: {exc}")

    print(
        f"[Tier 2 done] best_val_EER={best_eer:.2f}% | best_val_F1={best_f1:.4f} | "
        f"thr={best_thr:.4f} | saved={ckpt_path}"
    )
    return best_verifier, best_thr


def calibrate_pretrained_onnx(
    val_trials: list[dict[str, str]],
    cfg: dict,
) -> float | None:
    print("\n=== [Tier 3] Downloading & Calibrating Pretrained WeSpeaker ONNX ===")
    try:
        verifier = PretrainedONNXVerifier.load()
    except Exception as exc:
        print(f"[warn] Tier 3 pretrained ONNX unavailable: {exc}")
        return None

    sr = int(cfg["audio"]["sample_rate"])
    val_paths = sorted({r["enroll_path"] for r in val_trials} | {r["test_path"] for r in val_trials})
    val_embs: dict[str, np.ndarray] = {}
    for rel_p in tqdm(val_paths, desc="Tier 3 val embeds"):
        try:
            wav = load_audio(resolve_path(rel_p), target_sr=sr)
            val_embs[rel_p] = verifier.embed(wav, sr=sr)
        except Exception:
            continue
    val_trials = [
        r for r in val_trials if r["enroll_path"] in val_embs and r["test_path"] in val_embs
    ]

    val_scores = np.array(
        [verifier.score(val_embs[r["enroll_path"]], val_embs[r["test_path"]]) for r in val_trials],
        dtype=np.float32,
    )
    val_labels = np.array([int(r["label"]) for r in val_trials], dtype=np.int64)
    best_thr, val_f1, val_eer = calibrate_threshold(val_labels, val_scores)
    print(
        f"[Tier 3 done] {verifier.label} | val_EER={val_eer:.2f}% | "
        f"val_F1={val_f1:.4f} | thr={best_thr:.4f}"
    )
    return best_thr


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Task 1 speaker verification models.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-tdnn", action="store_true")
    parser.add_argument("--skip-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["training"]["seed"]))

    manifest_dir = resolve_path(cfg["dataset"]["manifest_dir"])
    checkpoints_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    thresholds_file = resolve_path(cfg["paths"]["thresholds_file"])

    train_rows = read_csv(manifest_dir / "train_manifest.csv")
    val_trials = read_csv(manifest_dir / "val_trials.csv")

    thresholds: dict[str, float] = {}
    if thresholds_file.exists():
        thresholds = json.loads(thresholds_file.read_text(encoding="utf-8"))

    if not args.skip_baseline:
        _, thr1 = train_classical_baseline(train_rows, val_trials, cfg, checkpoints_dir)
        thresholds["classical_baseline"] = thr1

    if not args.skip_tdnn:
        _, thr2 = train_custom_tdnn(
            train_rows, val_trials, cfg, checkpoints_dir, epochs_override=args.epochs
        )
        thresholds["custom_tdnn"] = thr2

    if not args.skip_pretrained:
        thr3 = calibrate_pretrained_onnx(val_trials, cfg)
        if thr3 is not None:
            thresholds["pretrained_onnx"] = thr3

    thresholds_file.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(f"\n[thresholds] Saved calibrated thresholds -> {thresholds_file}: {thresholds}")


if __name__ == "__main__":
    main()
