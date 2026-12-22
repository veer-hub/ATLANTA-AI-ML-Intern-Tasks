"""Tier 2: Custom PyTorch CRNN-CTC license plate recognizer with ONNX Runtime export/serving."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(ALPHABET)}  # 0 reserved for CTC blank
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET) + 1  # 37


def encode_label(text: str) -> list[int]:
    return [CHAR_TO_IDX[ch] for ch in text.upper() if ch in CHAR_TO_IDX]


def ctc_greedy_decode(probs_tc: np.ndarray) -> tuple[str, float]:
    """Decode (T, C) softmax probabilities with CTC collapse rules.

    Returns (decoded_text, mean_peak_confidence).
    """
    if probs_tc.ndim == 3:
        probs_tc = probs_tc[0]
    indices = np.argmax(probs_tc, axis=-1)
    max_probs = np.max(probs_tc, axis=-1)

    chars: list[str] = []
    confs: list[float] = []
    prev_idx = -1
    for t, idx in enumerate(indices):
        idx_i = int(idx)
        if idx_i != 0 and idx_i != prev_idx:
            ch = IDX_TO_CHAR.get(idx_i)
            if ch is not None:
                chars.append(ch)
                confs.append(float(max_probs[t]))
        prev_idx = idx_i

    conf = float(np.mean(confs)) if confs else 0.0
    return "".join(chars), round(conf, 4)


def preprocess_crop_for_crnn(
    crop_bgr: np.ndarray, img_height: int = 48, img_width: int = 160
) -> np.ndarray:
    """Aspect-preserving resize + edge padding -> float32 (3, H, W) in [-1, 1]."""
    h, w = crop_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((3, img_height, img_width), dtype=np.float32)

    scale = img_height / float(h)
    new_w = min(img_width, max(8, int(round(w * scale))))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(crop_bgr, (new_w, img_height), interpolation=interp)

    # Pad right with edge color if narrower than img_width
    if new_w < img_width:
        border_col = [int(np.median(resized[:, -2:, c])) for c in range(3)]
        pad = np.full((img_height, img_width - new_w, 3), border_col, dtype=np.uint8)
        canvas = np.hstack([resized, pad])
    else:
        canvas = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    return np.transpose(rgb, (2, 0, 1))


def build_crnn_model(num_classes: int = NUM_CLASSES, hidden_size: int = 128):
    """Build compact PyTorch CRNN (ConvNet + 2-layer BiGRU + Linear) for 3x48x160 inputs."""
    import torch.nn as nn

    class ConvBNAct(nn.Module):
        def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, p: int = 1):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, bias=False),
                nn.BatchNorm2d(c_out),
                nn.SiLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class ResBlock(nn.Module):
        def __init__(self, ch: int):
            super().__init__()
            self.conv1 = ConvBNAct(ch, ch)
            self.conv2 = nn.Sequential(
                nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
                nn.BatchNorm2d(ch),
            )
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            return self.act(x + self.conv2(self.conv1(x)))

    class PlateCRNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Input: (B, 3, 48, 160)
            self.cnn = nn.Sequential(
                ConvBNAct(3, 48),
                nn.MaxPool2d((2, 2)),  # 24 x 80
                ConvBNAct(48, 96),
                ResBlock(96),
                nn.MaxPool2d((2, 2)),  # 12 x 40
                ConvBNAct(96, 160),
                ResBlock(160),
                nn.MaxPool2d((2, 1)),  # 6 x 40
                ConvBNAct(160, 224),
                nn.MaxPool2d((2, 1)),  # 3 x 40
                nn.Conv2d(224, 256, kernel_size=(3, 1), stride=1, padding=0, bias=False),  # 1 x 40
                nn.BatchNorm2d(256),
                nn.SiLU(inplace=True),
                nn.Dropout2d(0.1),
            )
            self.rnn = nn.GRU(
                input_size=256,
                hidden_size=hidden_size,
                num_layers=2,
                bidirectional=True,
                batch_first=True,
                dropout=0.15,
            )
            self.head = nn.Linear(hidden_size * 2, num_classes)

        def forward(self, x):
            feat = self.cnn(x)  # (B, 256, 1, T=40)
            seq = feat.squeeze(2).permute(0, 2, 1)  # (B, T, 256)
            out, _ = self.rnn(seq)
            return self.head(out)  # (B, T, C) logits

    return PlateCRNN()


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


class CustomCRNNOCR:
    """Unified inference wrapper supporting PyTorch `.pt` or ONNX Runtime `.onnx`."""

    def __init__(
        self,
        pt_path: str | Path | None = None,
        onnx_path: str | Path | None = None,
        img_height: int = 48,
        img_width: int = 160,
        hidden_size: int = 128,
        prefer_onnx: bool = False,
    ) -> None:
        self.img_height = img_height
        self.img_width = img_width
        self._model = None
        self._device = None
        self._ort = None
        self._input_name = ""
        self.backend = "none"

        pt = Path(pt_path) if pt_path else None
        ox = Path(onnx_path) if onnx_path else None

        if prefer_onnx and ox and ox.exists():
            self._load_onnx(ox)
        elif pt and pt.exists():
            try:
                self._load_pt(pt, hidden_size=hidden_size)
            except ImportError:
                if ox and ox.exists():
                    self._load_onnx(ox)
                else:
                    raise
        elif ox and ox.exists():
            self._load_onnx(ox)
        else:
            raise FileNotFoundError(
                f"Neither CRNN .pt ({pt_path}) nor .onnx ({onnx_path}) checkpoint found."
            )

    def _load_pt(self, pt_path: Path, hidden_size: int) -> None:
        import torch

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(pt_path), map_location=self._device, weights_only=True)
        h_size = int(ckpt.get("hidden_size", hidden_size)) if isinstance(ckpt, dict) else hidden_size
        self.img_height = int(ckpt.get("img_height", self.img_height)) if isinstance(ckpt, dict) else self.img_height
        self.img_width = int(ckpt.get("img_width", self.img_width)) if isinstance(ckpt, dict) else self.img_width
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        self._model = build_crnn_model(num_classes=NUM_CLASSES, hidden_size=h_size)
        self._model.load_state_dict(state)
        self._model.to(self._device).eval()
        self.backend = f"pytorch_crnn ({self._device.type})"

    def _load_onnx(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self._ort = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
        self._input_name = self._ort.get_inputs()[0].name
        self.backend = f"onnx_crnn ({self._ort.get_providers()[0]})"

    def recognize(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 12:
            return "", 0.0
        inp = preprocess_crop_for_crnn(crop_bgr, self.img_height, self.img_width)[None, ...]

        if self._ort is not None:
            logits = self._ort.run(None, {self._input_name: inp})[0][0]
        else:
            import torch

            with torch.no_grad():
                t = torch.from_numpy(inp).to(self._device)
                logits = self._model(t)[0].cpu().numpy()

        probs = _softmax(logits, axis=-1)
        return ctc_greedy_decode(probs)

    def recognize_batch(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops_bgr:
            return []
        if self._ort is not None:
            return [self.recognize(c) for c in crops_bgr]
        import torch

        batch = np.stack(
            [preprocess_crop_for_crnn(c, self.img_height, self.img_width) for c in crops_bgr],
            axis=0,
        )
        with torch.no_grad():
            t = torch.from_numpy(batch).to(self._device)
            logits_b = self._model(t).cpu().numpy()
        return [ctc_greedy_decode(_softmax(logits_b[i], axis=-1)) for i in range(len(crops_bgr))]
