"""Zero-PyTorch ONNX Runtime wrapper for the trained custom MFCCSpeakerTDNN model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.audio.features import extract_mfcc_np
from src.models.base import SpeakerVerifierModel, cosine_score_01, l2_normalize


class CustomTDNNONNXVerifier(SpeakerVerifierModel):
    """Serves `checkpoints/mfcc_tdnn.onnx` using pure NumPy/SciPy + ONNX Runtime."""

    model_id = "custom_tdnn"
    label = "Custom MFCC-TDNN (Trained)"
    description = (
        "SE-TDNN + Attentive Stats Pooling trained on LibriSpeech train-clean-100 "
        "with AAM-Softmax (ONNX Runtime)."
    )
    default_threshold = 0.6841

    def __init__(self, onnx_path: str | Path, threshold: float = 0.6841) -> None:
        self.onnx_path = Path(onnx_path)
        self.default_threshold = float(threshold)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def embed(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        feats = extract_mfcc_np(wav, sr=sr, use_vad=True, preprocess=True)  # (120, T)
        inp = feats[np.newaxis, :, :].astype(np.float32)  # (1, 120, T)
        out = self.session.run([self.output_name], {self.input_name: inp})[0]
        return l2_normalize(np.asarray(out, dtype=np.float32).reshape(-1))

    def score(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        return cosine_score_01(emb1, emb2)

    @classmethod
    def load(
        cls,
        onnx_path: str | Path,
        threshold: float | None = None,
    ) -> CustomTDNNONNXVerifier:
        return cls(
            onnx_path=onnx_path,
            threshold=float(threshold if threshold is not None else 0.6841),
        )
