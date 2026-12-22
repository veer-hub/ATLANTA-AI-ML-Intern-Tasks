"""Tier 1: Classical OpenCV morphological/contour-based license plate detector."""

from __future__ import annotations

import cv2
import numpy as np

from src.detection.base import DetectionBox, nms_boxes


class ClassicalPlateDetector:
    """Zero-training computer vision baseline using Blackhat + Sobel-X morphology."""

    def __init__(self, max_boxes: int = 5) -> None:
        self.max_boxes = max_boxes

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float = 0.15,
        iou_thresh: float = 0.45,
    ) -> list[DetectionBox]:
        if image_bgr.size == 0:
            return []
        h, w = image_bgr.shape[:2]
        img_area = float(h * w)

        # Resize very large images for predictable morphological kernel behavior
        scale = 1.0
        work = image_bgr
        if max(h, w) > 960:
            scale = 960.0 / max(h, w)
            work = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))

        wh, ww = work.shape[:2]
        work_area = float(wh * ww)

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 50, 50)

        rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_k)

        # Combine horizontal gradient energy (vertical strokes of plate chars)
        grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)
        grad_x = np.absolute(grad_x)
        max_val = float(grad_x.max()) if grad_x.size else 0.0
        if max_val > 1e-6:
            grad_x = (grad_x / max_val * 255.0).astype(np.uint8)
        else:
            grad_x = np.zeros_like(gray)

        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        closed = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, close_k)
        _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        thresh = cv2.erode(thresh, None, iterations=1)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[DetectionBox] = []

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            box_area = float(cw * ch)
            if box_area < 0.002 * work_area or box_area > 0.40 * work_area:
                continue
            aspect = cw / max(ch, 1)
            if not (1.35 <= aspect <= 6.5):
                continue

            cnt_area = float(cv2.contourArea(cnt))
            rectangularity = cnt_area / max(box_area, 1.0)
            if rectangularity < 0.35:
                continue

            roi_edge = grad_x[y : y + ch, x : x + cw]
            edge_density = float(np.mean(roi_edge > 45)) if roi_edge.size else 0.0
            aspect_score = 1.0 - min(1.0, abs(aspect - 3.6) / 3.0)
            score = float(np.clip(0.45 * rectangularity + 0.35 * aspect_score + 0.20 * edge_density * 2.5, 0.0, 0.99))

            if score < conf_thresh:
                continue

            x1 = int(np.clip(round(x / scale), 0, w - 1))
            y1 = int(np.clip(round(y / scale), 0, h - 1))
            x2 = int(np.clip(round((x + cw) / scale), x1 + 1, w))
            y2 = int(np.clip(round((y + ch) / scale), y1 + 1, h))
            if (x2 - x1) * (y2 - y1) >= 0.0008 * img_area:
                candidates.append(DetectionBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=round(score, 4)))

        return nms_boxes(candidates, iou_thresh=iou_thresh)[: self.max_boxes]
