"""Tier 3: Pretrained `fast-plate-ocr` ONNX license plate recognizer."""

from __future__ import annotations

import numpy as np


class PretrainedFastPlateOCR:
    """Wraps `fast_plate_ocr.LicensePlateRecognizer` (supports v1.x PlatePrediction & legacy outputs)."""

    def __init__(self, model_name: str = "cct-xs-v2-global-model") -> None:
        from fast_plate_ocr import LicensePlateRecognizer

        self.model_name = model_name
        self._ocr = LicensePlateRecognizer(model_name)
        self.backend = f"fast_plate_ocr ({model_name})"

    def recognize(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 12:
            return "", 0.0

        res = self._ocr.run(crop_bgr, return_confidence=True)
        if isinstance(res, list) and res:
            item = res[0]
            # fast-plate-ocr >= 1.0 returns PlatePrediction(plate=..., char_probs=...)
            if hasattr(item, "plate"):
                clean_text = str(item.plate or "").replace("_", "").strip().upper()
                probs = getattr(item, "char_probs", None)
                if probs is not None and len(probs) > 0:
                    arr = np.asarray(probs, dtype=np.float32)
                    valid_len = max(1, len(clean_text))
                    conf = float(np.mean(arr[:valid_len])) if arr.size >= valid_len else float(np.mean(arr))
                else:
                    conf = 0.85 if clean_text else 0.0
                return clean_text, round(float(np.clip(conf, 0.0, 1.0)), 4)

            if isinstance(item, tuple) and len(item) == 2:
                text, confs = item
                clean_text = str(text).replace("_", "").strip().upper()
                arr = np.asarray(confs, dtype=np.float32)
                valid_len = max(1, len(clean_text))
                conf = float(np.mean(arr[:valid_len])) if arr.size >= valid_len else (float(np.mean(arr)) if arr.size else 0.0)
                return clean_text, round(float(np.clip(conf, 0.0, 1.0)), 4)

            text = str(item).replace("_", "").strip().upper()
            return text, 0.85 if text else 0.0

        return "", 0.0
