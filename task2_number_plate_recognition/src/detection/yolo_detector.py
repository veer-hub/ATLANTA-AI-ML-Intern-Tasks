"""Tier 2: Custom fine-tuned YOLOv11n license plate detector (PyTorch or ONNX Runtime)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.detection.base import DetectionBox, nms_boxes


class YOLOv11PlateDetector:
    """Supports both Ultralytics `.pt` (GPU/CPU) and lean ONNX Runtime `.onnx` serving."""

    def __init__(
        self,
        pt_path: str | Path | None = None,
        onnx_path: str | Path | None = None,
        imgsz: int = 640,
        prefer_onnx: bool = False,
    ) -> None:
        self.imgsz = imgsz
        self.backend = "none"
        self._yolo = None
        self._ort = None
        self._input_name = ""

        pt = Path(pt_path) if pt_path else None
        ox = Path(onnx_path) if onnx_path else None

        if prefer_onnx and ox and ox.exists():
            self._load_onnx(ox)
        elif pt and pt.exists():
            try:
                self._load_pt(pt)
            except ImportError:
                if ox and ox.exists():
                    self._load_onnx(ox)
                else:
                    raise
        elif ox and ox.exists():
            self._load_onnx(ox)
        else:
            raise FileNotFoundError(
                f"Neither YOLOv11 .pt ({pt_path}) nor .onnx ({onnx_path}) checkpoint found."
            )

    def _load_pt(self, pt_path: Path) -> None:
        import torch
        from ultralytics import YOLO

        self._device = 0 if torch.cuda.is_available() else "cpu"
        self._yolo = YOLO(str(pt_path))
        self.backend = f"ultralytics_pt ({'cuda' if self._device == 0 else 'cpu'})"

    def _load_onnx(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self._ort = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
        self._input_name = self._ort.get_inputs()[0].name
        self.backend = f"onnx ({self._ort.get_providers()[0]})"

    def _letterbox(self, bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        h, w = bgr.shape[:2]
        r = min(self.imgsz / max(h, 1), self.imgsz / max(w, 1))
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_w = (self.imgsz - nw) * 0.5
        pad_h = (self.imgsz - nh) * 0.5
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return padded, r, (left, top)

    def _detect_onnx(
        self, image_bgr: np.ndarray, conf_thresh: float, iou_thresh: float
    ) -> list[DetectionBox]:
        h, w = image_bgr.shape[:2]
        padded, r, (pad_l, pad_t) = self._letterbox(image_bgr)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        outputs = self._ort.run(None, {self._input_name: blob})[0]
        preds = np.squeeze(outputs, axis=0)
        # Ultralytics YOLOv8/v11 ONNX output shape is (4 + nc, num_anchors)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes: list[DetectionBox] = []
        for row in preds:
            if row.shape[0] < 5:
                continue
            cx, cy, bw, bh = row[:4]
            score = float(np.max(row[4:]))
            if score < conf_thresh:
                continue
            x1 = (cx - bw * 0.5 - pad_l) / r
            y1 = (cy - bh * 0.5 - pad_t) / r
            x2 = (cx + bw * 0.5 - pad_l) / r
            y2 = (cy + bh * 0.5 - pad_t) / r
            ix1 = int(np.clip(round(x1), 0, w - 1))
            iy1 = int(np.clip(round(y1), 0, h - 1))
            ix2 = int(np.clip(round(x2), ix1 + 1, w))
            iy2 = int(np.clip(round(y2), iy1 + 1, h))
            boxes.append(DetectionBox(x1=ix1, y1=iy1, x2=ix2, y2=iy2, confidence=round(score, 4)))

        return nms_boxes(boxes, iou_thresh=iou_thresh)

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
    ) -> list[DetectionBox]:
        if image_bgr.size == 0:
            return []
        if self._ort is not None:
            return self._detect_onnx(image_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh)

        results = self._yolo.predict(
            source=image_bgr,
            imgsz=self.imgsz,
            conf=conf_thresh,
            iou=iou_thresh,
            device=self._device,
            verbose=False,
        )
        boxes: list[DetectionBox] = []
        h, w = image_bgr.shape[:2]
        if results and results[0].boxes is not None:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), conf in zip(xyxy, confs):
                ix1 = int(np.clip(round(float(x1)), 0, w - 1))
                iy1 = int(np.clip(round(float(y1)), 0, h - 1))
                ix2 = int(np.clip(round(float(x2)), ix1 + 1, w))
                iy2 = int(np.clip(round(float(y2)), iy1 + 1, h))
                boxes.append(
                    DetectionBox(x1=ix1, y1=iy1, x2=ix2, y2=iy2, confidence=round(float(conf), 4))
                )
        return nms_boxes(boxes, iou_thresh=iou_thresh)
