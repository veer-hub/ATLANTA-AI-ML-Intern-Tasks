"""Shared detection dataclasses and geometry utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectionBox:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def to_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def nms_boxes(boxes: list[DetectionBox], iou_thresh: float = 0.45) -> list[DetectionBox]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    keep: list[DetectionBox] = []
    for cand in ordered:
        if all(compute_iou(cand.as_tuple(), k.as_tuple()) < iou_thresh for k in keep):
            keep.append(cand)
    return keep


def crop_with_padding(
    image_bgr: np.ndarray, box: DetectionBox, pad_ratio: float = 0.06
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    bw = box.width
    bh = box.height
    px = int(round(bw * pad_ratio))
    py = int(round(bh * pad_ratio))
    x1 = max(0, box.x1 - px)
    y1 = max(0, box.y1 - py)
    x2 = min(w, box.x2 + px)
    y2 = min(h, box.y2 + py)
    return image_bgr[y1:y2, x1:x2].copy()
