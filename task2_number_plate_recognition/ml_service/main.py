"""FastAPI ML microservice exposing REST + WebSocket ANPR APIs."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

IS_VERCEL = bool(os.environ.get("VERCEL"))
if IS_VERCEL:
    os.environ.setdefault("HOME", "/tmp")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path("/tmp/.cache").mkdir(parents=True, exist_ok=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_service.schemas import (  # noqa: E402
    DetectImageResponse,
    HealthResponse,
    ModelMeta,
    PlateDetectionSchema,
    ProcessVideoResponse,
    SampleItem,
    SamplesResponse,
    SightingSchema,
    StageTimings,
)
from src.config import load_config, resolve_path  # noqa: E402
from src.pipeline.registry import ANPRRegistry, PlatePrediction, draw_predictions  # noqa: E402
from src.pipeline.video_engine import SightingRecord, VideoANPRTracker  # noqa: E402

CFG = load_config()
REGISTRY = ANPRRegistry(CFG)


def _encode_jpeg_b64(bgr: np.ndarray, quality: int = 86, max_width: int = 1280) -> str:
    if bgr is None or bgr.size == 0:
        return ""
    out = bgr
    if out.shape[1] > max_width:
        scale = max_width / float(out.shape[1])
        out = cv2.resize(out, (max_width, max(1, int(out.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _plate_to_schema(p: PlatePrediction) -> PlateDetectionSchema:
    return PlateDetectionSchema(
        bbox=p.bbox,
        det_confidence=p.det_confidence,
        ocr_confidence=p.ocr_confidence,
        combined_confidence=p.combined_confidence,
        raw_text=p.raw_text,
        final_text=p.final_text,
        display_text=p.display_text,
        format_type=p.format_type,
        is_valid=p.is_valid,
        state_code=p.state_code,
        state_name=p.state_name,
        corrected=p.corrected,
        skew_angle_deg=p.skew_angle_deg,
        mean_luma=p.mean_luma,
        lighting_action=p.lighting_action,
        is_two_line=p.is_two_line,
        raw_crop_b64=_encode_jpeg_b64(p.raw_crop, quality=88, max_width=400),
        rectified_crop_b64=_encode_jpeg_b64(p.rectified_crop, quality=88, max_width=400),
        enhanced_crop_b64=_encode_jpeg_b64(p.enhanced_crop, quality=88, max_width=480),
    )


def _sighting_to_schema(s: SightingRecord) -> SightingSchema:
    return SightingSchema(
        track_id=s.track_id,
        first_seen_sec=s.first_seen_sec,
        last_seen_sec=s.last_seen_sec,
        frame_count=s.frame_count,
        consensus_plate=s.consensus_plate,
        display_plate=s.display_plate,
        raw_text=s.raw_text,
        format_type=s.format_type,
        state_code=s.state_code,
        state_name=s.state_name,
        avg_confidence=s.avg_confidence,
        lighting_action=s.lighting_action,
        skew_angle_deg=s.skew_angle_deg,
        is_two_line=s.is_two_line,
        best_crop_b64=_encode_jpeg_b64(s.best_crop_bgr, quality=86, max_width=320)
        if s.best_crop_bgr is not None
        else None,
    )


def _find_ffmpeg() -> str | None:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    cand = Path(r"C:\Program Files\WinGet\Links\ffmpeg.exe")
    return str(cand) if cand.exists() else None


def _transcode_h264(raw_mp4: Path, final_mp4: Path) -> None:
    ff = _find_ffmpeg()
    if not ff:
        shutil.move(str(raw_mp4), str(final_mp4))
        return
    try:
        subprocess.run(
            [
                ff,
                "-y",
                "-i",
                str(raw_mp4),
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-loglevel",
                "error",
                str(final_mp4),
            ],
            check=True,
        )
        raw_mp4.unlink(missing_ok=True)
    except subprocess.CalledProcessError:
        shutil.move(str(raw_mp4), str(final_mp4))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    REGISTRY.load_all(prefer_onnx=IS_VERCEL, include_pretrained=True)
    yield


app = FastAPI(
    title="ATLANTA Task 2 — ANPR ML Service",
    version="1.0.0",
    description=(
        "Automatic Number Plate Recognition REST & WebSocket API supporting "
        "Indian HSRP, BH-Series, 2-line plates, lighting/angle rectification, and 3-tier benchmarking."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

figures_dir = resolve_path(CFG["paths"]["figures_dir"])
if figures_dir.exists():
    app.mount("/ml/figures", StaticFiles(directory=str(figures_dir)), name="figures_dir")

outputs_dir = Path("/tmp/anpr_outputs") if IS_VERCEL else resolve_path(CFG["paths"]["outputs_dir"])
outputs_dir.mkdir(parents=True, exist_ok=True)
app.mount("/ml/outputs", StaticFiles(directory=str(outputs_dir)), name="outputs_dir")

samples_dir = resolve_path(CFG["dataset"]["samples_dir"])
if samples_dir.exists():
    app.mount("/ml/samples", StaticFiles(directory=str(samples_dir)), name="samples")


@app.get("/ml/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if not REGISTRY.detectors:
        REGISTRY.load_all(prefer_onnx=IS_VERCEL, include_pretrained=True)
    cuda_ok = False
    cuda_name: str | None = None
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        cuda_name = torch.cuda.get_device_name(0) if cuda_ok else None
    except ImportError:
        pass
    return HealthResponse(
        status="ok",
        device="cuda" if cuda_ok else "cpu",
        cuda_name=cuda_name,
        models=[ModelMeta(**m) for m in REGISTRY.list_metadata()],
        errors=REGISTRY.errors,
    )


@app.get("/ml/samples", response_model=SamplesResponse)
def list_samples() -> SamplesResponse:
    items: list[SampleItem] = []
    if samples_dir.exists():
        for p in sorted(samples_dir.iterdir()):
            ext = p.suffix.lower()
            if ext in {".jpg", ".jpeg", ".png"}:
                items.append(SampleItem(name=p.name, kind="image", url=f"/ml/samples/{p.name}"))
            elif ext in {".mp4", ".avi", ".mov", ".webm"} and not p.name.startswith("_"):
                items.append(SampleItem(name=p.name, kind="video", url=f"/ml/samples/{p.name}"))
    metrics_p = resolve_path(CFG["paths"]["metrics_file"])
    return SamplesResponse(samples=items, metrics_available=metrics_p.exists())


@app.get("/ml/metrics")
def get_metrics():
    metrics_p = resolve_path(CFG["paths"]["metrics_file"])
    if not metrics_p.exists():
        raise HTTPException(status_code=404, detail="metrics.json not generated yet.")
    return json.loads(metrics_p.read_text(encoding="utf-8"))


@app.post("/ml/detect-image", response_model=DetectImageResponse)
async def detect_image(
    image: UploadFile = File(...),
    tier: str = Form("custom_yolo_crnn"),
    enable_rectify: bool = Form(True),
    enable_lighting: bool = Form(True),
    enable_grammar: bool = Form(True),
    conf_thresh: float = Form(0.25),
) -> DetectImageResponse:
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode image (use JPG/PNG).")

    if not REGISTRY.detectors:
        REGISTRY.load_all(prefer_onnx=IS_VERCEL, include_pretrained=True)

    try:
        res = REGISTRY.predict_image(
            bgr,
            tier=tier,
            enable_rectify=enable_rectify,
            enable_lighting=enable_lighting,
            enable_grammar=enable_grammar,
            conf_thresh=float(np.clip(conf_thresh, 0.05, 0.95)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    annotated = draw_predictions(bgr, res.plates)
    return DetectImageResponse(
        tier=res.tier,
        image_width=int(bgr.shape[1]),
        image_height=int(bgr.shape[0]),
        annotated_image_b64=_encode_jpeg_b64(annotated, quality=88, max_width=1280),
        timings_ms=StageTimings(
            detect_ms=res.detect_ms,
            rectify_ms=res.rectify_ms,
            ocr_ms=res.ocr_ms,
            total_ms=res.total_ms,
        ),
        plates=[_plate_to_schema(p) for p in res.plates],
    )


@app.post("/ml/process-video", response_model=ProcessVideoResponse)
async def process_video(
    video: UploadFile = File(...),
    tier: str = Form("custom_yolo_crnn"),
    enable_rectify: bool = Form(True),
    enable_lighting: bool = Form(True),
    enable_grammar: bool = Form(True),
    conf_thresh: float = Form(0.25),
    max_frames: int = Form(240),
) -> ProcessVideoResponse:
    raw = await video.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty video upload.")

    if not REGISTRY.detectors:
        REGISTRY.load_all(prefer_onnx=IS_VERCEL, include_pretrained=True)

    suffix = Path(video.filename or "clip.mp4").suffix or ".mp4"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:10]
    raw_out = outputs_dir / f"anpr_{job_id}.raw.mp4"
    final_out = outputs_dir / f"anpr_{job_id}.mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
        tmp_in.write(raw)
        in_path = Path(tmp_in.name)

    try:
        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not decode video file.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        tracker = VideoANPRTracker(
            iou_thresh=float(CFG["tracker"]["iou_thresh"]),
            max_missed=int(CFG["tracker"]["max_missed"]),
            min_votes=int(CFG["tracker"]["min_votes"]),
        )
        frames = 0
        total_ms = 0.0
        while frames < max(1, min(max_frames, 600)):
            ok, frame = cap.read()
            if not ok:
                break
            ts = frames / max(fps, 1.0)
            res = REGISTRY.predict_image(
                frame,
                tier=tier,
                enable_rectify=enable_rectify,
                enable_lighting=enable_lighting,
                enable_grammar=enable_grammar,
                conf_thresh=float(np.clip(conf_thresh, 0.05, 0.95)),
            )
            total_ms += res.total_ms
            tracker.update(res.plates, ts)
            writer.write(draw_predictions(frame, res.plates))
            frames += 1

        cap.release()
        writer.release()
        _transcode_h264(raw_out, final_out)
        sightings = tracker.finalize()
    finally:
        in_path.unlink(missing_ok=True)
        raw_out.unlink(missing_ok=True)

    return ProcessVideoResponse(
        tier=tier,
        frames_processed=frames,
        fps=round(fps, 2),
        duration_sec=round(frames / max(fps, 1.0), 2),
        avg_frame_ms=round(total_ms / max(1, frames), 2),
        annotated_video_url=f"/ml/outputs/{final_out.name}",
        sightings=[_sighting_to_schema(s) for s in sightings],
    )


@app.websocket("/ml/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    if not REGISTRY.detectors:
        REGISTRY.load_all(prefer_onnx=IS_VERCEL, include_pretrained=True)

    config = {
        "tier": "custom_yolo_crnn",
        "enable_rectify": True,
        "enable_lighting": True,
        "enable_grammar": True,
        "conf_thresh": 0.25,
    }
    tracker = VideoANPRTracker(
        iou_thresh=float(CFG["tracker"]["iou_thresh"]),
        max_missed=int(CFG["tracker"]["max_missed"]),
        min_votes=int(CFG["tracker"]["min_votes"]),
    )
    start_t = time.monotonic()

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            jpeg_bytes: bytes | None = None
            if msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "config":
                    for k in ("tier", "enable_rectify", "enable_lighting", "enable_grammar", "conf_thresh"):
                        if k in data:
                            config[k] = data[k]
                    continue
                if data.get("type") == "frame" and data.get("data"):
                    raw_b64 = data["data"]
                    if "," in raw_b64:
                        raw_b64 = raw_b64.split(",", 1)[1]
                    jpeg_bytes = base64.b64decode(raw_b64)
            elif msg.get("bytes"):
                jpeg_bytes = msg["bytes"]

            if not jpeg_bytes:
                continue

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            res = REGISTRY.predict_image(
                bgr,
                tier=str(config["tier"]),
                enable_rectify=bool(config["enable_rectify"]),
                enable_lighting=bool(config["enable_lighting"]),
                enable_grammar=bool(config["enable_grammar"]),
                conf_thresh=float(config["conf_thresh"]),
            )
            newly = tracker.update(res.plates, time.monotonic() - start_t)
            payload = {
                "type": "result",
                "tier": res.tier,
                "timings_ms": {
                    "detect_ms": res.detect_ms,
                    "rectify_ms": res.rectify_ms,
                    "ocr_ms": res.ocr_ms,
                    "total_ms": res.total_ms,
                },
                "image_width": int(bgr.shape[1]),
                "image_height": int(bgr.shape[0]),
                "plates": [_plate_to_schema(p).model_dump() for p in res.plates],
                "confirmed_sightings": [_sighting_to_schema(s).model_dump() for s in newly],
            }
            await websocket.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        pass
