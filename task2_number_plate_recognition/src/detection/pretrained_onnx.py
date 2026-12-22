"""Tier 3: Pretrained open-image-models ONNX license plate detector."""

from __future__ import annotations

import numpy as np

from src.detection.base import DetectionBox, nms_boxes


class PretrainedONNXPlateDetector:
    """Wraps `open-image-models` LicensePlateDetector (auto-cached ONNX weights)."""

    def __init__(self, model_name: str = "yolo-v9-t-640-license-plate-end2end") -> None:
        from open_image_models import create_detector

        self.model_name = model_name
        self._detector = create_detector(model_name)
        self.backend = f"open_image_models ({model_name})"

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
    ) -> list[DetectionBox]:
        if image_bgr.size == 0:
            return []
        h, w = image_bgr.shape[:2]
        raw_results = self._detector.predict(image_bgr)
        boxes: list[DetectionBox] = []
        for det in raw_results or []:
            conf = float(det.confidence)
            if conf < conf_thresh:
                continue
            bb = det.bounding_box
            x1 = int(np.clip(round(float(bb.x1)), 0, w - 1))
            y1 = int(np.clip(round(float(bb.y1)), 0, h - 1))
            x2 = int(np.clip(round(float(bb.x2)), x1 + 1, w))
            y2 = int(np.clip(round(float(bb.y2)), y1 + 1, h))
            boxes.append(DetectionBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=round(conf, 4)))
        return nms_boxes(boxes, iou_thresh=iou_thresh)
