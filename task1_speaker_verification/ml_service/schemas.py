"""Pydantic response schemas for the FastAPI speaker verification microservice."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ModelMeta(BaseModel):
    id: str
    label: str
    description: str
    threshold: float
    ready: bool
    is_default: bool = False


class HealthResponse(BaseModel):
    status: str = "ok"
    device: str
    cuda_name: str | None = None
    sample_rate: int = 16000
    models: list[ModelMeta] = Field(default_factory=list)


class EnrollmentQuality(BaseModel):
    status: str
    total_sec: float
    voiced_sec: float
    speech_ratio: float
    rms_db: float
    snr_proxy_db: float
    peak_abs: float
    message: str
    vad_active_frames: int = 0


class EnrollResponse(BaseModel):
    quality: EnrollmentQuality
    embeddings: dict[str, list[float]]
    waveform_peaks: list[float]
    models_used: list[str]


class ChunkVerdict(BaseModel):
    timestamp_sec: float
    decision: str
    raw_score: float
    smoothed_score: float
    threshold: float
    speech_ratio: float
    rms_db: float
    latency_ms: float


class VerifyFileResponse(BaseModel):
    decision: str
    model_tier: str
    aggregate_score: float
    utterance_score: float
    threshold: float
    avg_latency_ms: float
    speech_ratio: float
    chunks: list[ChunkVerdict]
    metadata: dict[str, Any] = Field(default_factory=dict)
