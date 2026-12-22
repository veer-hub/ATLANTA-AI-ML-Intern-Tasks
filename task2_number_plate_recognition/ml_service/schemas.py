"""Pydantic schemas for FastAPI ANPR ML microservice."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ModelMeta(BaseModel):
    id: str
    label: str
    description: str
    available: bool
    detector_backend: str
    ocr_backend: str


class HealthResponse(BaseModel):
    status: str
    device: str
    cuda_name: str | None = None
    models: list[ModelMeta]
    errors: dict[str, str] = {}


class StageTimings(BaseModel):
    detect_ms: float
    rectify_ms: float
    ocr_ms: float
    total_ms: float


class PlateDetectionSchema(BaseModel):
    bbox: list[int]
    det_confidence: float
    ocr_confidence: float
    combined_confidence: float
    raw_text: str
    final_text: str
    display_text: str
    format_type: str
    is_valid: bool
    state_code: str | None = None
    state_name: str | None = None
    corrected: bool
    skew_angle_deg: float
    mean_luma: float
    lighting_action: str
    is_two_line: bool
    raw_crop_b64: str
    rectified_crop_b64: str
    enhanced_crop_b64: str


class DetectImageResponse(BaseModel):
    tier: str
    image_width: int
    image_height: int
    annotated_image_b64: str
    timings_ms: StageTimings
    plates: list[PlateDetectionSchema]


class SightingSchema(BaseModel):
    track_id: int
    first_seen_sec: float
    last_seen_sec: float
    frame_count: int
    consensus_plate: str
    display_plate: str
    raw_text: str
    format_type: str
    state_code: str | None = None
    state_name: str | None = None
    avg_confidence: float
    lighting_action: str
    skew_angle_deg: float
    is_two_line: bool
    best_crop_b64: str | None = None


class ProcessVideoResponse(BaseModel):
    tier: str
    frames_processed: int
    fps: float
    duration_sec: float
    avg_frame_ms: float
    annotated_video_url: str | None = None
    sightings: list[SightingSchema]


class SampleItem(BaseModel):
    name: str
    kind: str  # image | video
    url: str


class SamplesResponse(BaseModel):
    samples: list[SampleItem]
    metrics_available: bool = False
    extra: dict[str, Any] = {}
