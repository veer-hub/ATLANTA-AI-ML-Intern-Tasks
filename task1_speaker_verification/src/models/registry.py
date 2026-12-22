"""Unified model registry loading all 3 tiers (zero-PyTorch compatible via ONNX)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import resolve_path
from src.models.base import SpeakerVerifierModel
from src.models.baseline import ClassicalMFCCVerifier
from src.models.pretrained_onnx import PretrainedONNXVerifier
from src.models.tdnn_onnx import CustomTDNNONNXVerifier


def load_thresholds(path: Path | None = None) -> dict[str, float]:
    thr_path = path if path is not None else resolve_path("checkpoints/thresholds.json")
    if thr_path.exists():
        with thr_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {k: float(v) for k, v in data.items()}
    return {}


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


class ModelRegistry:
    """Registry for Tier 1, Tier 2 (default), and Tier 3 speaker verification models."""

    DEFAULT_MODEL_ID = "custom_tdnn"

    def __init__(self, device: str | None = None) -> None:
        self.device = device
        self.thresholds = load_thresholds()
        self.models: dict[str, SpeakerVerifierModel] = {}
        self.errors: dict[str, str] = {}
        self._pretrained_attempted = False

    def load_all(
        self,
        include_pretrained: bool = True,
        allow_pretrained_download: bool = False,
    ) -> None:
        self.thresholds = load_thresholds()
        ckpt_dir = resolve_path("checkpoints")

        # Tier 2: Custom trained MFCC-TDNN (PyTorch when installed locally, ONNX on serverless)
        tdnn_onnx_path = ckpt_dir / "mfcc_tdnn.onnx"
        tdnn_pt_path = ckpt_dir / "mfcc_tdnn.pt"
        if _has_torch() and tdnn_pt_path.exists():
            try:
                from src.models.tdnn import CustomTDNNVerifier

                self.models["custom_tdnn"] = CustomTDNNVerifier.load(
                    tdnn_pt_path,
                    device=self.device,
                    threshold=self.thresholds.get("custom_tdnn"),
                )
            except Exception as exc:
                self.errors["custom_tdnn"] = str(exc)
        elif tdnn_onnx_path.exists():
            try:
                self.models["custom_tdnn"] = CustomTDNNONNXVerifier.load(
                    tdnn_onnx_path,
                    threshold=self.thresholds.get("custom_tdnn"),
                )
            except Exception as exc:
                self.errors["custom_tdnn"] = str(exc)

        # Tier 1: Classical MFCC baseline
        baseline_path = ckpt_dir / "classical_baseline.joblib"
        if baseline_path.exists():
            try:
                self.models["classical_baseline"] = ClassicalMFCCVerifier.load(
                    baseline_path,
                    threshold=self.thresholds.get("classical_baseline"),
                )
            except Exception as exc:
                self.errors["classical_baseline"] = str(exc)

        # Tier 3: Pretrained WeSpeaker ONNX benchmark
        if include_pretrained:
            pretrained_dir = ckpt_dir / "pretrained"
            onnx_files = sorted(pretrained_dir.glob("*.onnx")) if pretrained_dir.exists() else []
            if onnx_files:
                try:
                    self.models["pretrained_onnx"] = PretrainedONNXVerifier.load(
                        onnx_files[0],
                        threshold=self.thresholds.get("pretrained_onnx"),
                    )
                except Exception as exc:
                    self.errors["pretrained_onnx"] = str(exc)
            elif allow_pretrained_download and not self._pretrained_attempted:
                self._pretrained_attempted = True
                try:
                    self.models["pretrained_onnx"] = PretrainedONNXVerifier.load(
                        threshold=self.thresholds.get("pretrained_onnx"),
                    )
                except Exception as exc:
                    self.errors["pretrained_onnx"] = str(exc)

    def get(self, model_id: str | None = None) -> SpeakerVerifierModel:
        if not self.models:
            self.load_all()
        key = model_id or self.DEFAULT_MODEL_ID
        if key in self.models:
            return self.models[key]
        if self.DEFAULT_MODEL_ID in self.models:
            raise KeyError(f"Model '{key}' is not loaded. Available: {list(self.models.keys())}")
        raise RuntimeError(f"No speaker verification models loaded. Errors: {self.errors}")

    def list_metadata(self) -> list[dict[str, Any]]:
        order = ["custom_tdnn", "classical_baseline", "pretrained_onnx"]
        items: list[dict[str, Any]] = []
        for mid in order:
            if mid in self.models:
                m = self.models[mid]
                items.append(
                    {
                        "id": m.model_id,
                        "label": m.label,
                        "description": m.description,
                        "threshold": round(float(m.default_threshold), 4),
                        "ready": True,
                        "is_default": mid == self.DEFAULT_MODEL_ID,
                    }
                )
            elif mid in self.errors:
                items.append(
                    {
                        "id": mid,
                        "label": mid,
                        "description": f"Unavailable: {self.errors[mid]}",
                        "threshold": 0.65,
                        "ready": False,
                        "is_default": False,
                    }
                )
        return items
