"""Tier 1: Classical contour-segmented HOG/pixel LogisticRegression OCR baseline."""

from __future__ import annotations

import string
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression

ALPHABET = string.digits + string.ascii_uppercase
CHAR_SIZE = (20, 28)  # (width, height)

_FONTS = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
]


def _extract_char_feature(gray_patch: np.ndarray) -> np.ndarray:
    resized = cv2.resize(gray_patch, CHAR_SIZE, interpolation=cv2.INTER_AREA)
    # Normalize intensity and append horizontal/vertical projection descriptors
    norm = resized.astype(np.float32) / 255.0
    h_proj = norm.mean(axis=1)
    v_proj = norm.mean(axis=0)
    return np.concatenate([norm.ravel(), h_proj, v_proj])


def train_classical_char_classifier(save_path: str | Path, seed: int = 42) -> Path:
    """Train a lightweight non-deep baseline glyph classifier on standard fonts."""
    rng = np.random.default_rng(seed)
    fonts = [p for p in _FONTS if Path(p).exists()]
    xs: list[np.ndarray] = []
    ys: list[int] = []

    for label_idx, ch in enumerate(ALPHABET):
        for fpath in fonts or [None]:
            for _ in range(18):
                canvas = Image.new("L", (34, 42), 0)
                draw = ImageDraw.Draw(canvas)
                fsize = int(rng.integers(24, 32))
                try:
                    font = ImageFont.truetype(fpath, fsize) if fpath else ImageFont.load_default()
                except OSError:
                    font = ImageFont.load_default()
                bbox = draw.textbbox((0, 0), ch, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                tx = (34 - tw) // 2 + int(rng.integers(-2, 3))
                ty = (42 - th) // 2 - bbox[1] + int(rng.integers(-2, 3))
                draw.text((tx, ty), ch, fill=255, font=font)
                arr = np.array(canvas)

                if rng.random() < 0.6:
                    ang = float(rng.uniform(-7.0, 7.0))
                    m = cv2.getRotationMatrix2D((17, 21), ang, 1.0)
                    arr = cv2.warpAffine(arr, m, (34, 42))
                if rng.random() < 0.4:
                    arr = cv2.GaussianBlur(arr, (3, 3), 0)

                ys_nz, xs_nz = np.where(arr > 40)
                if len(xs_nz) > 4:
                    patch = arr[ys_nz.min() : ys_nz.max() + 1, xs_nz.min() : xs_nz.max() + 1]
                else:
                    patch = arr
                xs.append(_extract_char_feature(patch))
                ys.append(label_idx)

    x_mat = np.vstack(xs)
    y_vec = np.array(ys, dtype=np.int64)
    clf = LogisticRegression(max_iter=400, C=2.0)
    clf.fit(x_mat, y_vec)

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "alphabet": ALPHABET}, out)
    return out


class ClassicalContourOCR:
    """Zero-deep-learning contour-segmentation baseline OCR."""

    def __init__(self, model_path: str | Path) -> None:
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(f"Classical OCR classifier not found: {p}")
        bundle = joblib.load(p)
        self._clf: LogisticRegression = bundle["clf"]
        self.alphabet: str = bundle["alphabet"]

    def recognize(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 16:
            return "", 0.0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] < 48:
            scale = 48.0 / max(gray.shape[0], 1)
            gray = cv2.resize(gray, (int(gray.shape[1] * scale), 48), interpolation=cv2.INTER_CUBIC)

        gh, gw = gray.shape[:2]
        # Auto-invert so characters are white on black
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if float(np.mean(bin_img > 0)) > 0.55:
            bin_img = 255 - bin_img

        contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        char_boxes: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if ch < gh * 0.28 or ch > gh * 0.96:
                continue
            if cw < 3 or cw > gw * 0.28:
                continue
            aspect = cw / max(ch, 1)
            if not (0.12 <= aspect <= 1.2):
                continue
            char_boxes.append((x, y, cw, ch))

        char_boxes.sort(key=lambda b: b[0])
        if not char_boxes:
            return "", 0.0

        chars: list[str] = []
        confs: list[float] = []
        for x, y, cw, ch in char_boxes[:12]:
            patch = bin_img[y : y + ch, x : x + cw]
            feat = _extract_char_feature(patch)[None, :]
            probs = self._clf.predict_proba(feat)[0]
            idx = int(np.argmax(probs))
            chars.append(self.alphabet[idx])
            confs.append(float(probs[idx]))

        return "".join(chars), float(np.mean(confs)) if confs else 0.0
