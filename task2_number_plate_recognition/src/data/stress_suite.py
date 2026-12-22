"""Deterministic lighting, glare, perspective-tilt, and motion-blur stress test suite."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

STRESS_CONDITIONS = (
    "normal",
    "low_light",
    "glare",
    "tilt_15",
    "tilt_30",
    "motion_blur",
)


def _apply_gamma(image_bgr: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / max(gamma, 1e-3)
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image_bgr, table)


def _perspective_tilt(
    image_bgr: np.ndarray,
    angle_deg: float,
    seed: int,
    bbox: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    h, w = image_bgr.shape[:2]
    rng = np.random.default_rng(seed)
    sign = 1.0 if rng.random() >= 0.5 else -1.0
    theta = sign * angle_deg

    # Affine rotation around center
    rot_m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), theta, 1.0)
    rot_m3 = np.vstack([rot_m, [0.0, 0.0, 1.0]])

    # Mild horizontal foreshortening (perspective keystone)
    persp_shift = min(0.16, abs(angle_deg) * 0.0045)
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if sign > 0:
        dst_pts = np.float32(
            [
                [w * persp_shift * 0.4, h * persp_shift * 0.5],
                [w * (1.0 - persp_shift * 0.2), 0],
                [w * (1.0 - persp_shift * 0.5), h * (1.0 - persp_shift * 0.4)],
                [0, h],
            ]
        )
    else:
        dst_pts = np.float32(
            [
                [w * persp_shift * 0.2, 0],
                [w * (1.0 - persp_shift * 0.4), h * persp_shift * 0.5],
                [w, h],
                [w * persp_shift * 0.5, h * (1.0 - persp_shift * 0.4)],
            ]
        )

    persp_m = cv2.getPerspectiveTransform(src_pts, dst_pts)
    combo = persp_m @ rot_m3

    # Compute expanded canvas to avoid clipping rotated plate crops
    corners = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float32)
    warped_corners = cv2.perspectiveTransform(corners, combo)[0]
    min_xy = warped_corners.min(axis=0)
    max_xy = warped_corners.max(axis=0)

    out_w = max(w, int(math.ceil(max_xy[0] - min_xy[0])))
    out_h = max(h, int(math.ceil(max_xy[1] - min_xy[1])))
    translate = np.array([[1, 0, -min_xy[0]], [0, 1, -min_xy[1]], [0, 0, 1]], dtype=np.float64)
    final_m = translate @ combo

    warped = cv2.warpPerspective(
        image_bgr,
        final_m,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    new_bbox = None
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        pts = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
        tpts = cv2.perspectiveTransform(pts, final_m)[0]
        nx1 = int(np.clip(tpts[:, 0].min(), 0, out_w - 1))
        ny1 = int(np.clip(tpts[:, 1].min(), 0, out_h - 1))
        nx2 = int(np.clip(tpts[:, 0].max(), 0, out_w - 1))
        ny2 = int(np.clip(tpts[:, 1].max(), 0, out_h - 1))
        new_bbox = (nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2))

    return warped, new_bbox


def _motion_blur(image_bgr: np.ndarray, kernel_size: int = 11) -> np.ndarray:
    k = max(3, kernel_size | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(image_bgr, -1, kernel)


def apply_stress_condition(
    image_bgr: np.ndarray,
    condition: str,
    seed: int = 42,
    bbox: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Apply a deterministic perturbation for robustness benchmarking."""
    if condition == "normal":
        return image_bgr.copy(), bbox

    rng = np.random.default_rng(seed)

    if condition == "low_light":
        # Nighttime underexposure + sensor noise
        dark = _apply_gamma(image_bgr, 0.36)
        dark = np.clip(dark.astype(np.float32) * 0.72, 0, 255)
        noise = rng.normal(0.0, 6.5, size=dark.shape).astype(np.float32)
        return np.clip(dark + noise, 0, 255).astype(np.uint8), bbox

    if condition == "glare":
        # Directional specular washout + headlight/sun glare blob
        h, w = image_bgr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = w * float(rng.uniform(0.25, 0.75))
        cy = h * float(rng.uniform(0.2, 0.8))
        sigma_x = max(w * 0.38, 12.0)
        sigma_y = max(h * 0.45, 12.0)
        glow = np.exp(-(((xx - cx) ** 2) / (2 * sigma_x**2) + ((yy - cy) ** 2) / (2 * sigma_y**2)))
        out = image_bgr.astype(np.float32) * 1.15 + glow[..., None] * 145.0 + 30.0
        return np.clip(out, 0, 255).astype(np.uint8), bbox

    if condition == "tilt_15":
        return _perspective_tilt(image_bgr, 15.0, seed=seed, bbox=bbox)

    if condition == "tilt_30":
        return _perspective_tilt(image_bgr, 30.0, seed=seed, bbox=bbox)

    if condition == "motion_blur":
        k = 11 if image_bgr.shape[1] >= 120 else 7
        return _motion_blur(image_bgr, kernel_size=k), bbox

    raise ValueError(f"Unknown stress condition: {condition!r}")


def describe_stress_conditions() -> list[dict[str, Any]]:
    return [
        {"id": "normal", "label": "Normal"},
        {"id": "low_light", "label": "Low-Light / Night"},
        {"id": "glare", "label": "Glare / Overexposed"},
        {"id": "tilt_15", "label": "Tilt ±15°"},
        {"id": "tilt_30", "label": "Tilt ±30°"},
        {"id": "motion_blur", "label": "Motion Blur"},
    ]
