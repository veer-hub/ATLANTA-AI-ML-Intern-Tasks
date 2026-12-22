"""Synthetic Indian HSRP (single/two-line) and Bharat (BH) Series plate generator.

Used strictly for OCR training augmentation — never included in validation/test splits.
"""

from __future__ import annotations

import csv
import random
import string
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.ocr.postprocess import INDIAN_STATE_CODES

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\seguisb.ttf",
    r"C:\Windows\Fonts\verdanab.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
]

_AVAILABLE_FONTS: list[str] = [p for p in _FONT_CANDIDATES if Path(p).exists()]

_PLATE_THEMES = [
    # (bg_bgr, fg_bgr, weight) — private white, commercial yellow, EV green, rental black
    ((242, 242, 240), (18, 18, 22), 0.56),
    ((42, 204, 244), (16, 16, 20), 0.24),
    ((62, 138, 42), (244, 244, 244), 0.10),
    ((28, 28, 30), (45, 208, 244), 0.06),
    ((238, 238, 235), (28, 28, 180), 0.04),
]


def _load_font(size: int, rng: random.Random) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if _AVAILABLE_FONTS:
        font_path = rng.choice(_AVAILABLE_FONTS)
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _sample_plate_text(rng: random.Random) -> tuple[str, list[str], bool]:
    """Return (compact_text, display_lines, is_two_line)."""
    kind = rng.random()
    if kind < 0.16:
        # Bharat (BH) Series: YY BH NNNN LL
        yy = f"{rng.randint(21, 27):02d}"
        nnnn = f"{rng.randint(0, 9999):04d}"
        ll = "".join(rng.choices(string.ascii_uppercase, k=2))
        text = f"{yy}BH{nnnn}{ll}"
        if rng.random() < 0.25:
            return text, [f"{yy} BH", f"{nnnn} {ll}"], True
        sep = " " if rng.random() < 0.7 else ""
        return text, [f"{yy}{sep}BH{sep}{nnnn}{sep}{ll}"], False

    if kind < 0.90:
        # Standard Indian HSRP
        st = rng.choice(list(INDIAN_STATE_CODES.keys()))
        rto = f"{rng.randint(1, 99):02d}" if rng.random() < 0.92 else f"{rng.randint(1, 9)}"
        ser_len = rng.choices([1, 2, 3], weights=[0.18, 0.72, 0.10], k=1)[0]
        ser = "".join(rng.choices(string.ascii_uppercase, k=ser_len))
        num = f"{rng.randint(0, 9999):04d}"
        text = f"{st}{rto}{ser}{num}"
        if rng.random() < 0.30:
            # Two-line plate (common on scooters, motorcycles, trucks, autos)
            return text, [f"{st} {rto}", f"{ser} {num}"], True
        sep = rng.choice([" ", " ", "-", ""])
        return text, [f"{st}{sep}{rto}{sep}{ser}{sep}{num}"], False

    # Generic alphanumeric (global fallback coverage)
    length = rng.randint(5, 8)
    text = "".join(rng.choices(string.ascii_uppercase + string.digits, k=length))
    return text, [text], False


def _render_plate_bgr(
    lines: list[str], is_two_line: bool, rng: random.Random
) -> np.ndarray:
    weights = [t[2] for t in _PLATE_THEMES]
    bg_bgr, fg_bgr, _ = rng.choices(_PLATE_THEMES, weights=weights, k=1)[0]
    bg_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
    fg_rgb = (fg_bgr[2], fg_bgr[1], fg_bgr[0])

    # Small random tone jitter
    def jitter(c: int) -> int:
        return int(np.clip(c + rng.randint(-16, 16), 0, 255))

    bg_rgb = (jitter(bg_rgb[0]), jitter(bg_rgb[1]), jitter(bg_rgb[2]))

    if is_two_line:
        w, h = rng.randint(140, 195), rng.randint(92, 125)
    else:
        w, h = rng.randint(210, 300), rng.randint(54, 78)

    img = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)

    # Border & corner bolts
    if rng.random() < 0.85:
        draw.rectangle([2, 2, w - 3, h - 3], outline=fg_rgb, width=rng.randint(1, 3))

    left_pad = 8
    if rng.random() < 0.65:
        # Blue HSRP "IND" strip
        strip_w = int(w * rng.uniform(0.085, 0.115))
        draw.rectangle([3, 3, strip_w, h - 4], fill=(22, 62, 168))
        ind_font = _load_font(max(9, int(h * 0.16)), rng)
        draw.text((5, int(h * 0.62)), "IND", fill=(242, 244, 248), font=ind_font)
        left_pad = strip_w + 6

    if is_two_line:
        fsize = int(h * rng.uniform(0.32, 0.40))
        font = _load_font(fsize, rng)
        for idx, line in enumerate(lines[:2]):
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = left_pad + max(0, (w - left_pad - 6 - tw) // 2)
            ty = int(h * (0.06 if idx == 0 else 0.50)) + max(0, (h // 2 - 6 - th) // 2)
            draw.text((tx, ty), line, fill=fg_rgb, font=font)
    else:
        line = lines[0]
        fsize = int(h * rng.uniform(0.56, 0.72))
        font = _load_font(fsize, rng)
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        while tw > (w - left_pad - 10) and fsize > 14:
            fsize -= 2
            font = _load_font(fsize, rng)
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = left_pad + max(0, (w - left_pad - 6 - tw) // 2)
        ty = max(2, (h - th) // 2 - bbox[1])
        draw.text((tx, ty), line, fill=fg_rgb, font=font)

    if rng.random() < 0.7:
        r = max(2, h // 22)
        for bx in (left_pad + 4, w - 10):
            draw.ellipse([bx - r, 8 - r, bx + r, 8 + r], fill=(80, 80, 85))

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return _augment_plate(bgr, rng)


def _augment_plate(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = bgr.shape[:2]

    # Mild perspective warp (including steeper tilts so OCR learns tilted plates)
    if rng.random() < 0.75:
        dx = w * rng.uniform(0.0, 0.08)
        dy = h * rng.uniform(0.0, 0.14)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32(
            [
                [rng.uniform(0, dx), rng.uniform(0, dy)],
                [w - rng.uniform(0, dx), rng.uniform(0, dy)],
                [w - rng.uniform(0, dx), h - rng.uniform(0, dy)],
                [rng.uniform(0, dx), h - rng.uniform(0, dy)],
            ]
        )
        m = cv2.getPerspectiveTransform(src, dst)
        bgr = cv2.warpPerspective(bgr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Small rotation
    if rng.random() < 0.55:
        angle = rng.uniform(-12.0, 12.0)
        rot_m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        bgr = cv2.warpAffine(bgr, rot_m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Illumination gradient / shadow / glare
    mode = rng.random()
    if mode < 0.25:
        # Low light
        factor = rng.uniform(0.32, 0.65)
        bgr = np.clip(bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    elif mode < 0.45:
        # Glare streak
        grad = np.linspace(rng.uniform(0.9, 1.05), rng.uniform(1.15, 1.45), w, dtype=np.float32)
        if rng.random() < 0.5:
            grad = grad[::-1]
        bgr = np.clip(bgr.astype(np.float32) * grad[None, :, None] + rng.uniform(10, 45), 0, 255).astype(np.uint8)
    elif mode < 0.65:
        # Shadow ramp
        grad = np.linspace(rng.uniform(0.45, 0.75), rng.uniform(0.95, 1.15), w, dtype=np.float32)
        if rng.random() < 0.5:
            grad = grad[::-1]
        bgr = np.clip(bgr.astype(np.float32) * grad[None, :, None], 0, 255).astype(np.uint8)

    # Blur / JPEG artifacts / noise
    if rng.random() < 0.35:
        k = rng.choice([3, 5])
        bgr = cv2.GaussianBlur(bgr, (k, k), 0)
    if rng.random() < 0.25:
        k = rng.choice([3, 5, 7])
        kern = np.zeros((k, k), dtype=np.float32)
        kern[k // 2, :] = 1.0 / k
        bgr = cv2.filter2D(bgr, -1, kern)
    if rng.random() < 0.5:
        sigma = rng.uniform(2.0, 9.0)
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, sigma, bgr.shape)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Slight downscale-upscale to mimic low-res CCTV crops
    if rng.random() < 0.35:
        scale = rng.uniform(0.45, 0.75)
        small = cv2.resize(bgr, (max(24, int(w * scale)), max(16, int(h * scale))))
        bgr = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    return bgr


def generate_synthetic_ocr_dataset(
    out_dir: str | Path,
    manifest_csv: str | Path,
    count: int = 4000,
    seed: int = 42,
) -> int:
    """Generate deterministic synthetic Indian HSRP / BH / 2-line crops for OCR training."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = Path(manifest_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    rows: list[tuple[str, str, str, str, str]] = []
    for i in range(count):
        plate_text, lines, is_two_line = _sample_plate_text(rng)
        img = _render_plate_bgr(lines, is_two_line, rng)
        fname = f"syn_{i:05d}.jpg"
        fpath = out_path / fname
        cv2.imwrite(str(fpath), img, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(68, 95)])
        src = "synthetic_indian_2line" if is_two_line else "synthetic_indian_hsrp"
        st = plate_text[:2] if plate_text[:2] in INDIAN_STATE_CODES else ("BH" if "BH" in plate_text[2:4] else "GEN")
        rows.append((str(fpath), plate_text, src, st, f"syn_{i:05d}"))

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "plate_text", "source", "state", "sha256"])
        writer.writerows(rows)

    return len(rows)
