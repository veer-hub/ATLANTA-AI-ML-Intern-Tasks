"""Tier 3: Pretrained WeSpeaker ONNX benchmark model (ECAPA-TDNN c512 / CAM++)."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.audio.features import extract_kaldi_fbank
from src.audio.preprocess import extract_voiced_audio, preprocess_waveform
from src.config import resolve_path
from src.models.base import SpeakerVerifierModel, cosine_score_01, l2_normalize

# Official HuggingFace / WeSpeaker public ONNX model mirrors
PRETRAINED_CANDIDATES: list[tuple[str, list[str]]] = [
    (
        "voxceleb_ECAPA512.onnx",
        [
            "https://huggingface.co/Wespeaker/wespeaker-voxceleb-ecapa-tdnn512/resolve/main/voxceleb_ECAPA512.onnx",
            "https://huggingface.co/Wespeaker/wespeaker-voxceleb-ecapa-tdnn512/resolve/main/voxceleb_ECAPA512_LM.onnx",
            "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus-LM/resolve/main/voxceleb_CAM%2B%2B_LM.onnx",
        ],
    ),
    (
        "voxceleb_CAM++.onnx",
        [
            "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus-LM/resolve/main/voxceleb_CAM%2B%2B_LM.onnx",
            "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx",
        ],
    ),
]


def ensure_pretrained_onnx(cache_dir: Path | None = None) -> Path:
    """Return path to cached pretrained WeSpeaker ONNX file, downloading if missing."""
    primary_dir = cache_dir if cache_dir is not None else resolve_path("checkpoints/pretrained")
    tmp_dir = Path(tempfile.gettempdir()) / "atlanta_pretrained"

    # Check read-only packaged dir and writable /tmp fallback
    for check_dir in (primary_dir, tmp_dir):
        if check_dir.exists():
            for fname, _ in PRETRAINED_CANDIDATES:
                candidate = check_dir / fname
                if candidate.exists() and candidate.stat().st_size > 1_000_000:
                    return candidate

    write_dir = tmp_dir if os.environ.get("VERCEL") else primary_dir
    try:
        write_dir.mkdir(parents=True, exist_ok=True)
        probe = write_dir / ".write_test"
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        write_dir = tmp_dir
        write_dir.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    for fname, urls in PRETRAINED_CANDIDATES:
        target = write_dir / fname
        for url in urls:
            try:
                print(f"[download] Trying pretrained ONNX: {url}")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, target.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        out.write(chunk)
                if target.exists() and target.stat().st_size > 1_000_000:
                    print(f"[done] Saved pretrained ONNX to {target} ({target.stat().st_size / 1e6:.1f} MB)")
                    return target
                target.unlink(missing_ok=True)
            except Exception as exc:
                target.unlink(missing_ok=True)
                errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Failed to download pretrained WeSpeaker ONNX model from all mirrors:\n" + "\n".join(errors)
    )


class PretrainedONNXVerifier(SpeakerVerifierModel):
    """Benchmark verifier running a pretrained WeSpeaker ONNX model on 80-bin Kaldi Fbank."""

    model_id = "pretrained_onnx"
    label = "Pretrained WeSpeaker ONNX"
    description = "Pretrained VoxCeleb ECAPA-TDNN/CAM++ ONNX benchmark (80-bin Kaldi Fbank + CMN)."
    default_threshold = 0.72

    def __init__(self, onnx_path: str | Path, threshold: float = 0.72) -> None:
        self.onnx_path = Path(onnx_path)
        self.default_threshold = float(threshold)
        providers = ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        if "CAM" in self.onnx_path.name.upper():
            self.label = "Pretrained WeSpeaker CAM++ (ONNX)"
        else:
            self.label = "Pretrained WeSpeaker ECAPA-c512 (ONNX)"

    def embed(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        x = preprocess_waveform(x, sr=sr, pre_emphasis=0.0, target_dbfs=-23.0)
        voiced, _, _ = extract_voiced_audio(x, sr=sr)
        if voiced.size >= int(0.4 * sr):
            x = voiced
        if x.size < int(0.25 * sr):
            x = np.pad(x, (0, max(int(0.25 * sr) - x.size, 0)))

        # CRITICAL: Kaldi fbank expects int16 scale (* 32768.0) + CMN
        feats = extract_kaldi_fbank(x, sr=sr, num_mel_bins=80)  # (T, 80)
        inp = feats[np.newaxis, :, :]  # (1, T, 80)
        outputs = self.session.run([self.output_name], {self.input_name: inp})
        emb = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        return l2_normalize(emb)

    def score(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        return cosine_score_01(emb1, emb2)

    @classmethod
    def load(cls, path: str | Path | None = None, threshold: float | None = None) -> PretrainedONNXVerifier:
        onnx_path = Path(path) if path is not None else ensure_pretrained_onnx()
        return cls(onnx_path=onnx_path, threshold=float(threshold if threshold is not None else 0.72))
