"""Angle rectification, adaptive lighting/glare normalization, and 2-line plate splitting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RectificationResult:
    raw_crop: np.ndarray
    rectified_crop: np.ndarray
    enhanced_crop: np.ndarray
    skew_angle_deg: float
    mean_luma: float
    lighting_action: str  # normal | brightened | glare_suppressed | disabled
    is_two_line: bool


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _try_quad_warp(crop_bgr: np.ndarray, min_skew_deg: float = 5.5) -> tuple[np.ndarray | None, float]:
    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 40:
        return None, 0.0

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0

    img_area = float(h * w)
    best_quad: np.ndarray | None = None
    best_area = 0.0

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
        area = cv2.contourArea(cnt)
        # Require a dominant outer plate contour (>= 62% of crop) so inner borders never clip chars
        if area < 0.62 * img_area or area > 0.96 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > best_area:
                best_area = area
                best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is None:
        return None, 0.0

    rect = _order_quad_points(best_quad)
    (tl, tr, br, bl) = rect
    width_top = float(np.linalg.norm(tr - tl))
    width_bot = float(np.linalg.norm(br - bl))
    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))
    max_w = int(round(max(width_top, width_bot)))
    max_h = int(round(max(height_left, height_right)))

    if max_w < 32 or max_h < 16:
        return None, 0.0
    aspect = max_w / max(max_h, 1)
    if not (1.1 <= aspect <= 7.0):
        return None, 0.0

    angle = math.degrees(math.atan2(float(tr[1] - tl[1]), float(tr[0] - tl[0])))
    # Do not distort already-level normal crops
    if abs(angle) < min_skew_deg:
        return None, 0.0

    dst = np.float32([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]])
    mat = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(crop_bgr, mat, (max_w, max_h), borderMode=cv2.BORDER_REPLICATE)
    return warped, angle


def estimate_skew_angle(crop_bgr: np.ndarray, max_skew_deg: float = 32.0) -> float:
    """Estimate dominant horizontal skew angle (degrees) via Hough line segments."""
    h, w = crop_bgr.shape[:2]
    if h < 16 or w < 32:
        return 0.0

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    min_len = max(16, int(w * 0.25))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25, minLineLength=min_len, maxLineGap=10)
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if abs(dx) < 1e-3:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if abs(ang) <= max_skew_deg:
            angles.append(ang)
            weights.append(math.hypot(dx, dy))

    if len(angles) < 2:
        return 0.0

    # Weighted median is robust against stray character strokes
    order = np.argsort(angles)
    sorted_ang = np.array(angles)[order]
    sorted_w = np.array(weights)[order]
    cum = np.cumsum(sorted_w)
    idx = int(np.searchsorted(cum, cum[-1] * 0.5))
    return float(sorted_ang[min(idx, len(sorted_ang) - 1)])


def _trim_vertical_border(image_bgr: np.ndarray, orig_h: int) -> np.ndarray:
    """Trim replicated border padding added during affine deskew using Sobel-X text energy."""
    h, w = image_bgr.shape[:2]
    if h <= int(orig_h * 1.12) or h < 24:
        return image_bgr

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    row_energy = grad_x.mean(axis=1)
    max_e = float(row_energy.max()) if row_energy.size else 0.0
    if max_e <= 1e-3:
        return image_bgr

    active = np.where(row_energy >= 0.22 * max_e)[0]
    if len(active) < max(10, orig_h // 4):
        return image_bgr

    pad = max(3, int(round((active[-1] - active[0] + 1) * 0.16)))
    y1 = max(0, int(active[0]) - pad)
    y2 = min(h, int(active[-1]) + 1 + pad)
    # Guard against over-aggressive trim
    if (y2 - y1) < max(14, int(orig_h * 0.45)):
        center = h // 2
        half = min(h // 2, int(round(orig_h * 0.58)))
        y1 = max(0, center - half)
        y2 = min(h, center + half)
    return image_bgr[y1:y2, :]


def _deskew_affine(crop_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    center = (w * 0.5, h * 0.5)
    rot_m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a = abs(rot_m[0, 0])
    sin_a = abs(rot_m[0, 1])
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    rot_m[0, 2] += (new_w * 0.5) - center[0]
    rot_m[1, 2] += (new_h * 0.5) - center[1]
    rotated = cv2.warpAffine(
        crop_bgr,
        rot_m,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return _trim_vertical_border(rotated, orig_h=h)


def _apply_gamma(image_bgr: np.ndarray, gamma: float) -> np.ndarray:
    # gamma < 1 brightens dark images; gamma > 1 darkens overexposed images
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image_bgr, table)


def normalize_lighting(
    crop_bgr: np.ndarray,
    dark_luma_thresh: float = 85.0,
    glare_luma_thresh: float = 185.0,
    glare_sat_frac: float = 0.20,
) -> tuple[np.ndarray, float, str]:
    """Adaptive gamma + LAB CLAHE normalization (gentle on normal-exposure tiny plates)."""
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_luma = float(np.mean(l_chan))
    sat_frac = float(np.mean(l_chan > 240))

    if mean_luma < dark_luma_thresh:
        gamma = float(np.clip(mean_luma / 145.0, 0.42, 0.72))
        adjusted = _apply_gamma(crop_bgr, gamma)
        clip_limit = 2.4
        action = "brightened"
    elif mean_luma > glare_luma_thresh or sat_frac > glare_sat_frac:
        adjusted = _apply_gamma(crop_bgr, 1.45)
        clip_limit = 2.0
        action = "glare_suppressed"
    else:
        # Normal exposure: gentle LAB CLAHE only, preserving crisp strokes on small 15-25px plates
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_chan)
        merged = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
        return merged, mean_luma, "normal"

    lab2 = cv2.cvtColor(adjusted, cv2.COLOR_BGR2LAB)
    l2, a2, b2 = cv2.split(lab2)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(4, 4))
    l2_eq = clahe.apply(l2)
    merged = cv2.cvtColor(cv2.merge([l2_eq, a2, b2]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), sigmaX=0.9)
    sharpened = cv2.addWeighted(merged, 1.18, blur, -0.18, 0)
    return sharpened, mean_luma, action


def _is_bimodal_two_line(crop_bgr: np.ndarray, orig_aspect: float, thresh: float) -> bool:
    """Confirm a plate is truly two-line (never slice single-line tilted plates in half)."""
    h, w = crop_bgr.shape[:2]
    if h < 36 or orig_aspect >= thresh:
        return False

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    bg_is_light = float(np.median(gray)) >= 120.0
    ink = ((255 - gray) if bg_is_light else gray).astype(np.float32)

    top_band = float(ink[int(h * 0.10) : max(int(h * 0.10) + 1, int(h * 0.42)), :].mean())
    bot_band = float(ink[int(h * 0.58) : max(int(h * 0.58) + 1, int(h * 0.90)), :].mean())
    mid_slice = ink[int(h * 0.38) : max(int(h * 0.38) + 1, int(h * 0.62)), :].mean(axis=1)
    mid_min = float(mid_slice.min()) if mid_slice.size else 0.0

    # Clear horizontal gap separating two ink rows OR very boxy square-like aspect ratio
    if mid_min > 1e-3 and top_band >= 1.25 * mid_min and bot_band >= 1.25 * mid_min:
        return True
    return orig_aspect < 1.65 and top_band > 15.0 and bot_band > 15.0


def split_two_line_plate(crop_bgr: np.ndarray, target_height: int = 48) -> np.ndarray:
    """Split a 2-line Indian plate at the horizontal minimum-ink row and stitch side-by-side."""
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    bg_is_light = float(np.median(gray)) >= 120.0
    ink = (255 - gray) if bg_is_light else gray
    ink_norm = ink.astype(np.float32)

    y_start = int(h * 0.35)
    y_end = max(y_start + 2, int(h * 0.65))
    row_energy = ink_norm[y_start:y_end, :].mean(axis=1)
    split_row = y_start + int(np.argmin(row_energy))

    pad = max(1, int(h * 0.03))
    top = crop_bgr[0 : min(h, split_row + pad), :]
    bot = crop_bgr[max(0, split_row - pad) : h, :]
    if top.shape[0] < 8 or bot.shape[0] < 8:
        return crop_bgr

    def _resize_h(strip: np.ndarray) -> np.ndarray:
        sh, sw = strip.shape[:2]
        nw = max(16, int(round(sw * (target_height / max(sh, 1)))))
        return cv2.resize(strip, (nw, target_height), interpolation=cv2.INTER_CUBIC)

    top_r = _resize_h(top)
    bot_r = _resize_h(bot)
    border_color = [int(np.median(crop_bgr[:, :, c])) for c in range(3)]
    spacer = np.full((target_height, 6, 3), border_color, dtype=np.uint8)
    return np.hstack([top_r, spacer, bot_r])


def rectify_and_enhance(
    crop_bgr: np.ndarray,
    enable_rectify: bool = True,
    enable_lighting: bool = True,
    handle_two_line: bool = True,
    two_line_aspect_thresh: float = 1.9,
    dark_luma_thresh: float = 85.0,
    glare_luma_thresh: float = 185.0,
    glare_sat_frac: float = 0.20,
    min_skew_deg: float = 5.5,
    max_skew_deg: float = 32.0,
) -> RectificationResult:
    """Full Stage-2 rectification, lighting/glare normalization, and 2-line stitching."""
    raw = crop_bgr.copy()
    if raw.size == 0 or raw.shape[0] < 6 or raw.shape[1] < 12:
        luma = float(np.mean(raw)) if raw.size else 0.0
        return RectificationResult(
            raw_crop=raw,
            rectified_crop=raw.copy(),
            enhanced_crop=raw.copy(),
            skew_angle_deg=0.0,
            mean_luma=luma,
            lighting_action="disabled",
            is_two_line=False,
        )

    orig_aspect = raw.shape[1] / max(raw.shape[0], 1)
    rectified = raw.copy()
    skew_angle = 0.0

    if enable_rectify:
        warped, quad_angle = _try_quad_warp(raw, min_skew_deg=min_skew_deg)
        if warped is not None and abs(quad_angle) <= max_skew_deg:
            rectified = warped
            skew_angle = quad_angle
        else:
            est = estimate_skew_angle(raw, max_skew_deg=max_skew_deg)
            skew_angle = est
            if abs(est) >= min_skew_deg:
                rectified = _deskew_affine(raw, est)

    if enable_lighting:
        enhanced, mean_luma, action = normalize_lighting(
            rectified,
            dark_luma_thresh=dark_luma_thresh,
            glare_luma_thresh=glare_luma_thresh,
            glare_sat_frac=glare_sat_frac,
        )
    else:
        gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        enhanced = rectified.copy()
        action = "disabled"

    # Use both raw & rectified aspect ratios plus bimodal valley check to prevent slicing single-line plates
    eff_aspect = max(orig_aspect, rectified.shape[1] / max(rectified.shape[0], 1))
    is_two_line = False
    if handle_two_line and _is_bimodal_two_line(enhanced, orig_aspect=eff_aspect, thresh=two_line_aspect_thresh):
        enhanced = split_two_line_plate(enhanced, target_height=48)
        is_two_line = True

    return RectificationResult(
        raw_crop=raw,
        rectified_crop=rectified,
        enhanced_crop=enhanced,
        skew_angle_deg=round(float(skew_angle), 2),
        mean_luma=round(float(mean_luma), 1),
        lighting_action=action,
        is_two_line=is_two_line,
    )
