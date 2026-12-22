"""Unified 3-tier ANPR pipeline registry mirroring Task 1's ModelRegistry."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.config import load_config, resolve_path
from src.detection.base import DetectionBox, crop_with_padding
from src.detection.classical import ClassicalPlateDetector
from src.detection.pretrained_onnx import PretrainedONNXPlateDetector
from src.detection.yolo_detector import YOLOv11PlateDetector
from src.ocr.classical_ocr import ClassicalContourOCR
from src.ocr.crnn_ctc import CustomCRNNOCR
from src.ocr.postprocess import PlateValidationResult, format_and_validate_plate
from src.ocr.pretrained_ocr import PretrainedFastPlateOCR
from src.rectification.enhance import RectificationResult, rectify_and_enhance


@dataclass
class PlatePrediction:
    bbox: list[int]
    det_confidence: float
    raw_crop: np.ndarray
    rectified_crop: np.ndarray
    enhanced_crop: np.ndarray
    skew_angle_deg: float
    mean_luma: float
    lighting_action: str
    is_two_line: bool
    raw_text: str
    final_text: str
    display_text: str
    format_type: str
    is_valid: bool
    state_code: str | None
    state_name: str | None
    corrected: bool
    ocr_confidence: float
    combined_confidence: float


@dataclass
class ImagePredictionResult:
    tier: str
    plates: list[PlatePrediction] = field(default_factory=list)
    detect_ms: float = 0.0
    rectify_ms: float = 0.0
    ocr_ms: float = 0.0
    total_ms: float = 0.0


def draw_predictions(image_bgr: np.ndarray, plates: list[PlatePrediction]) -> np.ndarray:
    """Render clean bounding boxes and color-coded plate labels onto a copy of the frame."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thick = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.55, min(1.0, min(h, w) / 720.0))

    for p in plates:
        x1, y1, x2, y2 = p.bbox
        if p.format_type == "INDIAN_HSRP":
            color = (34, 197, 94)  # emerald
        elif p.format_type == "INDIAN_BH":
            color = (245, 158, 11)  # amber
        else:
            color = (234, 179, 8) if p.is_valid else (107, 114, 128)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
        label = f"{p.display_text or 'NO_TEXT'} ({p.combined_confidence * 100:.0f}%)"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = y1 - 8 if y1 - th - 12 > 0 else y2 + th + 10
        tx = max(2, min(x1, w - tw - 10))
        cv2.rectangle(canvas, (tx - 2, ty - th - 6), (tx + tw + 6, ty + baseline + 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (tx + 2, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (12, 16, 20),
            2,
            cv2.LINE_AA,
        )
    return canvas


class ANPRRegistry:
    """Manages Classical, Custom YOLOv11n+CRNN-CTC, and Pretrained ONNX ANPR tiers."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.cfg = config or load_config()
        self.detectors: dict[str, Any] = {}
        self.ocrs: dict[str, Any] = {}
        self.errors: dict[str, str] = {}

    def load_all(self, prefer_onnx: bool = False, include_pretrained: bool = True) -> None:
        # Tier 1: Classical OpenCV + Contour HOG/LogReg OCR
        self.detectors["classical_cv"] = ClassicalPlateDetector()
        cls_path = resolve_path(self.cfg["paths"]["classical_char_clf"])
        if cls_path.exists():
            try:
                self.ocrs["classical_cv"] = ClassicalContourOCR(cls_path)
            except Exception as exc:
                self.errors["classical_cv_ocr"] = str(exc)

        # Tier 2: Custom Fine-Tuned YOLOv11n + Custom PyTorch CRNN-CTC
        try:
            self.detectors["custom_yolo_crnn"] = YOLOv11PlateDetector(
                pt_path=resolve_path(self.cfg["paths"]["yolo_pt"]),
                onnx_path=resolve_path(self.cfg["paths"]["yolo_onnx"]),
                imgsz=int(self.cfg["detection"]["imgsz"]),
                prefer_onnx=prefer_onnx,
            )
        except Exception as exc:
            self.errors["custom_yolo_detector"] = str(exc)

        try:
            self.ocrs["custom_yolo_crnn"] = CustomCRNNOCR(
                pt_path=resolve_path(self.cfg["paths"]["crnn_pt"]),
                onnx_path=resolve_path(self.cfg["paths"]["crnn_onnx"]),
                img_height=int(self.cfg["ocr"]["img_height"]),
                img_width=int(self.cfg["ocr"]["img_width"]),
                hidden_size=int(self.cfg["ocr"]["hidden_size"]),
                prefer_onnx=prefer_onnx,
            )
        except Exception as exc:
            self.errors["custom_crnn_ocr"] = str(exc)

        # Tier 3: Pretrained open-image-models ONNX + fast-plate-ocr ONNX
        if include_pretrained:
            try:
                self.detectors["pretrained_onnx"] = PretrainedONNXPlateDetector(
                    model_name=str(self.cfg["detection"]["pretrained_model"])
                )
            except Exception as exc:
                self.errors["pretrained_detector"] = str(exc)

            try:
                self.ocrs["pretrained_onnx"] = PretrainedFastPlateOCR(
                    model_name=str(self.cfg["ocr"]["pretrained_model"])
                )
            except Exception as exc:
                self.errors["pretrained_ocr"] = str(exc)

    def available_tiers(self) -> list[str]:
        return [
            t
            for t in ("custom_yolo_crnn", "pretrained_onnx", "classical_cv")
            if t in self.detectors and t in self.ocrs
        ]

    def list_metadata(self) -> list[dict[str, Any]]:
        specs = [
            (
                "custom_yolo_crnn",
                "Tier 2 · Custom YOLOv11n + CRNN-CTC",
                "Fine-tuned YOLOv11n detector + custom PyTorch BiGRU-CTC OCR trained on Indian & global plates",
            ),
            (
                "pretrained_onnx",
                "Tier 3 · Pretrained Fast-ALPR ONNX",
                "open-image-models YOLOv9t ONNX detector + fast-plate-ocr ONNX benchmark",
            ),
            (
                "classical_cv",
                "Tier 1 · Classical OpenCV Baseline",
                "Blackhat + Sobel morphology detector + contour-segmented LogisticRegression OCR",
            ),
        ]
        out: list[dict[str, Any]] = []
        for tid, label, desc in specs:
            det = self.detectors.get(tid)
            ocr = self.ocrs.get(tid)
            out.append(
                {
                    "id": tid,
                    "label": label,
                    "description": desc,
                    "available": bool(det is not None and ocr is not None),
                    "detector_backend": getattr(det, "backend", "opencv_morphology") if det else "unavailable",
                    "ocr_backend": getattr(ocr, "backend", "sklearn_logreg") if ocr else "unavailable",
                }
            )
        return out

    def predict_image(
        self,
        image_bgr: np.ndarray,
        tier: str = "custom_yolo_crnn",
        enable_rectify: bool = True,
        enable_lighting: bool = True,
        enable_grammar: bool = True,
        conf_thresh: float | None = None,
    ) -> ImagePredictionResult:
        if tier not in self.detectors or tier not in self.ocrs:
            avail = self.available_tiers()
            if not avail:
                raise RuntimeError(f"No ANPR tiers are loaded. Errors: {self.errors}")
            raise ValueError(f"Tier {tier!r} unavailable. Available: {avail}")

        det = self.detectors[tier]
        ocr = self.ocrs[tier]
        rcfg = self.cfg["rectification"]
        pad_ratio = float(self.cfg["detection"]["pad_ratio"])
        iou_thresh = float(self.cfg["detection"]["iou_thresh"])
        c_thresh = float(conf_thresh if conf_thresh is not None else self.cfg["detection"]["conf_thresh"])
        if tier == "classical_cv" and conf_thresh is None:
            c_thresh = 0.20

        t0 = time.perf_counter()
        boxes: list[DetectionBox] = det.detect(image_bgr, conf_thresh=c_thresh, iou_thresh=iou_thresh)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        rectify_ms = 0.0
        ocr_ms = 0.0
        plates: list[PlatePrediction] = []

        # Tier 1 baseline deliberately runs unrectified unless caller overrides via UI toggle
        eff_rectify = enable_rectify
        eff_lighting = enable_lighting

        for box in boxes:
            raw_crop = crop_with_padding(image_bgr, box, pad_ratio=pad_ratio)
            if raw_crop.size == 0:
                continue

            tr0 = time.perf_counter()
            rres: RectificationResult = rectify_and_enhance(
                raw_crop,
                enable_rectify=eff_rectify,
                enable_lighting=eff_lighting,
                handle_two_line=bool(rcfg["handle_two_line"]),
                two_line_aspect_thresh=float(rcfg["two_line_aspect_thresh"]),
                dark_luma_thresh=float(rcfg["dark_luma_thresh"]),
                glare_luma_thresh=float(rcfg["glare_luma_thresh"]),
                glare_sat_frac=float(rcfg["glare_sat_frac"]),
                min_skew_deg=float(rcfg["min_skew_deg"]),
                max_skew_deg=float(rcfg["max_skew_deg"]),
            )
            rectify_ms += (time.perf_counter() - tr0) * 1000.0

            to0 = time.perf_counter()
            raw_text, ocr_conf = ocr.recognize(rres.enhanced_crop)
            ocr_ms += (time.perf_counter() - to0) * 1000.0

            vres: PlateValidationResult = format_and_validate_plate(
                raw_text, enable_indian_grammar=enable_grammar
            )
            combined = float(np.clip(0.35 * box.confidence + 0.65 * ocr_conf, 0.0, 1.0))

            plates.append(
                PlatePrediction(
                    bbox=box.to_list(),
                    det_confidence=round(float(box.confidence), 4),
                    raw_crop=rres.raw_crop,
                    rectified_crop=rres.rectified_crop,
                    enhanced_crop=rres.enhanced_crop,
                    skew_angle_deg=rres.skew_angle_deg,
                    mean_luma=rres.mean_luma,
                    lighting_action=rres.lighting_action,
                    is_two_line=rres.is_two_line,
                    raw_text=vres.raw_text,
                    final_text=vres.final_text,
                    display_text=vres.display_text,
                    format_type=vres.format_type,
                    is_valid=vres.is_valid,
                    state_code=vres.state_code,
                    state_name=vres.state_name,
                    corrected=vres.corrected,
                    ocr_confidence=round(float(ocr_conf), 4),
                    combined_confidence=round(combined, 4),
                )
            )

        total_ms = detect_ms + rectify_ms + ocr_ms
        return ImagePredictionResult(
            tier=tier,
            plates=plates,
            detect_ms=round(detect_ms, 2),
            rectify_ms=round(rectify_ms, 2),
            ocr_ms=round(ocr_ms, 2),
            total_ms=round(total_ms, 2),
        )
