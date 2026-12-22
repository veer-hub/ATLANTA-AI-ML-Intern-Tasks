"""Tier 2: Custom PyTorch MFCC-TDNN speaker embedding network with AAM-Softmax."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.audio.features import MFCCExtractor
from src.audio.preprocess import extract_voiced_audio, preprocess_waveform
from src.models.base import SpeakerVerifierModel, cosine_score_01, l2_normalize


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D feature maps."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, mid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class SEResTDNNBlock(nn.Module):
    """Dilated residual TDNN block with Squeeze-and-Excitation (ECAPA-inspired)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 2) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
            ),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.BatchNorm1d(channels),
        )
        self.se = SEBlock1D(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.block(x))
        return self.act(x + out)


class AttentiveStatsPooling(nn.Module):
    """Pools `(B, C, T)` -> `(B, 2*C)` via attention-weighted mean and std."""

    def __init__(self, channels: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, attn_dim, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(attn_dim, channels, kernel_size=1),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.attn(x)  # (B, C, T)
        mean = torch.sum(x * weights, dim=-1)
        var = torch.sum(weights * (x - mean.unsqueeze(-1)).pow(2), dim=-1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=1)


class MFCCSpeakerTDNN(nn.Module):
    """Compact ECAPA-style TDNN mapping `(B, 120, T)` MFCC+Δ+ΔΔ -> L2-norm 128-dim emb."""

    def __init__(
        self,
        in_channels: int = 120,
        channels: int = 256,
        embed_dim: int = 128,
        attn_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.embed_dim = embed_dim

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.layer1 = SEResTDNNBlock(channels, kernel_size=3, dilation=2)
        self.layer2 = SEResTDNNBlock(channels, kernel_size=3, dilation=3)
        self.layer3 = SEResTDNNBlock(channels, kernel_size=3, dilation=4)

        self.mfa = nn.Sequential(
            nn.Conv1d(channels * 3, channels * 3, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.pooling = AttentiveStatsPooling(channels * 3, attn_dim=attn_dim)
        self.pool_bn = nn.BatchNorm1d(channels * 6)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(channels * 6, embed_dim)
        self.emb_bn = nn.BatchNorm1d(embed_dim)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Accepts `(B, 120, T)` -> returns L2-normalized `(B, embed_dim)`."""
        x = self.stem(feats)
        h1 = self.layer1(x)
        h2 = self.layer2(h1)
        h3 = self.layer3(h2)
        cat = torch.cat([h1, h2, h3], dim=1)
        m = self.mfa(cat)
        p = self.pool_bn(self.pooling(m))
        emb = self.emb_bn(self.fc(self.dropout(p)))
        return F.normalize(emb, p=2, dim=1)


class AAMSoftmaxLoss(nn.Module):
    """Additive Angular Margin Softmax (ArcFace) for discriminative speaker embeddings."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        margin: float = 0.2,
        scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Compute in float32 for AMP stability
        emb = F.normalize(embeddings.float(), p=2, dim=1)
        w = F.normalize(self.weight.float(), p=2, dim=1)
        cosine = F.linear(emb, w).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp_min(1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits = logits * self.scale
        loss = F.cross_entropy(logits, labels.long())
        return loss, logits


class CustomTDNNVerifier(SpeakerVerifierModel):
    """Inference wrapper around a trained `MFCCSpeakerTDNN` checkpoint."""

    model_id = "custom_tdnn"
    label = "Custom MFCC-TDNN (Trained)"
    description = "PyTorch SE-TDNN + Attentive Stats Pooling trained on LibriSpeech train-clean-100 with AAM-Softmax."
    default_threshold = 0.68

    def __init__(
        self,
        model: MFCCSpeakerTDNN,
        extractor: MFCCExtractor | None = None,
        device: str | torch.device | None = None,
        threshold: float = 0.68,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.extractor = (extractor if extractor is not None else MFCCExtractor()).to(self.device).eval()
        self.default_threshold = float(threshold)

    @torch.no_grad()
    def embed(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        x = preprocess_waveform(x, sr=sr)
        voiced, _, _ = extract_voiced_audio(x, sr=sr)
        if voiced.size >= int(0.4 * sr):
            x = voiced
        if x.size < 400:
            x = np.pad(x, (0, max(400 - x.size, 0)))

        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)
        feats = self.extractor(tensor)
        emb = self.model(feats).squeeze(0).cpu().numpy()
        return l2_normalize(emb)

    @torch.no_grad()
    def embed_batch(self, wavs: list[np.ndarray], sr: int = 16000) -> np.ndarray:
        """Fast batched inference helper for evaluation."""
        out: list[np.ndarray] = []
        for w in wavs:
            out.append(self.embed(w, sr=sr))
        return np.stack(out, axis=0)

    def score(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        return cosine_score_01(emb1, emb2)

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        threshold: float | None = None,
    ) -> CustomTDNNVerifier:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("model_config", {})
        net = MFCCSpeakerTDNN(
            in_channels=int(cfg.get("in_channels", 120)),
            channels=int(cfg.get("channels", 256)),
            embed_dim=int(cfg.get("embed_dim", 128)),
            attn_dim=int(cfg.get("attn_dim", 128)),
        )
        net.load_state_dict(ckpt["state_dict"])
        thr = float(threshold if threshold is not None else ckpt.get("threshold", 0.68))
        return cls(model=net, device=device, threshold=thr)
