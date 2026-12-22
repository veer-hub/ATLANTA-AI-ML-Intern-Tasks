"""FastAPI ML microservice exposing REST + WebSocket speaker verification APIs."""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_service.schemas import (  # noqa: E402
    ChunkVerdict,
    EnrollmentQuality,
    EnrollResponse,
    HealthResponse,
    ModelMeta,
    VerifyFileResponse,
)
from src.audio.preprocess import (  # noqa: E402
    compute_waveform_peaks,
    extract_voiced_audio,
    load_audio,
    validate_enrollment_audio,
)
from src.config import load_config, resolve_path  # noqa: E402
from src.models.registry import ModelRegistry  # noqa: E402
from src.realtime.engine import RealtimeVerificationSession  # noqa: E402

CFG = load_config()
REGISTRY = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    REGISTRY.load_all(include_pretrained=True, allow_pretrained_download=True)
    yield


app = FastAPI(
    title="ATLANTA Task 1 — Speaker Verification ML Service",
    version="1.0.0",
    description=(
        "Real-time open-set speaker verification REST and WebSocket API backed by "
        "a 3-tier hybrid model suite (Custom MFCC-TDNN, Classical MFCC, Pretrained WeSpeaker ONNX)."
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
    app.mount("/ml/figures", StaticFiles(directory=str(figures_dir)), name="ml_figures")


@app.get("/ml/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if not REGISTRY.models or (
        "pretrained_onnx" not in REGISTRY.models and not REGISTRY._pretrained_attempted
    ):
        REGISTRY.load_all(include_pretrained=True, allow_pretrained_download=True)
    cuda_ok = False
    cuda_name: str | None = None
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        cuda_name = torch.cuda.get_device_name(0) if cuda_ok else None
    except ImportError:
        cuda_ok = False
    return HealthResponse(
        status="ok",
        device="cuda" if cuda_ok else "cpu",
        cuda_name=cuda_name,
        sample_rate=int(CFG["audio"]["sample_rate"]),
        models=[ModelMeta(**m) for m in REGISTRY.list_metadata()],
    )


@app.post("/ml/enroll", response_model=EnrollResponse)
async def enroll(audio: UploadFile = File(...)) -> EnrollResponse:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    sr = int(CFG["audio"]["sample_rate"])
    try:
        wav = load_audio(raw, target_sr=sr)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode audio (use 16kHz WAV or FLAC): {exc}",
        ) from exc

    quality_dict = validate_enrollment_audio(
        wav,
        sr=sr,
        min_voiced_sec=float(CFG["enrollment"]["min_voiced_sec"]),
        clip_threshold=float(CFG["enrollment"]["clip_threshold"]),
        max_clip_ratio=float(CFG["enrollment"]["max_clip_ratio"]),
    )
    if quality_dict["status"] != "AUDIO_OK":
        raise HTTPException(status_code=422, detail=quality_dict)

    if not REGISTRY.models:
        REGISTRY.load_all(include_pretrained=True, allow_pretrained_download=True)

    embeddings: dict[str, list[float]] = {}
    for mid, model in REGISTRY.models.items():
        emb = model.embed(wav, sr=sr)
        embeddings[mid] = [round(float(v), 6) for v in emb.tolist()]

    return EnrollResponse(
        quality=EnrollmentQuality(**quality_dict),
        embeddings=embeddings,
        waveform_peaks=compute_waveform_peaks(wav, n_bars=120),
        models_used=list(embeddings.keys()),
    )


@app.post("/ml/verify", response_model=VerifyFileResponse)
async def verify_file(
    audio: UploadFile = File(...),
    target_embedding: str = Form(...),
    model_tier: str = Form("custom_tdnn"),
    threshold: float | None = Form(None),
) -> VerifyFileResponse:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    try:
        emb_list = json.loads(target_embedding)
        target_vec = np.asarray(emb_list, dtype=np.float32).reshape(-1)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid target_embedding JSON: {exc}") from exc

    sr = int(CFG["audio"]["sample_rate"])
    try:
        wav = load_audio(raw, target_sr=sr)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

    try:
        model = REGISTRY.get(model_tier)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    thr = float(threshold if threshold is not None else model.default_threshold)
    rt_cfg = CFG["realtime"]
    session = RealtimeVerificationSession(
        model=model,
        target_embedding=target_vec,
        threshold=thr,
        sr=sr,
        window_sec=float(rt_cfg["window_sec"]),
        min_window_sec=float(rt_cfg["min_window_sec"]),
        hop_sec=float(rt_cfg["hop_sec"]),
        ema_alpha=float(rt_cfg["ema_alpha"]),
        hysteresis=float(rt_cfg["hysteresis"]),
        min_speech_ratio=float(CFG["vad"]["min_speech_ratio"]),
        silence_rms_db=float(rt_cfg["silence_rms_db"]),
    )

    chunks = session.push_chunk(wav)
    if not chunks:
        last = session.flush()
        if last is not None:
            chunks = [last]

    _, _, speech_ratio = extract_voiced_audio(wav, sr=sr)

    t0 = time.perf_counter()
    utt_emb = model.embed(wav, sr=sr)
    utt_score = float(model.score(target_vec, utt_emb))
    utt_lat_ms = (time.perf_counter() - t0) * 1000.0

    speech_chunks = [c for c in chunks if c["decision"] != "SILENCE"]
    if not speech_chunks and speech_ratio < 0.15:
        decision = "SILENCE"
        agg_score = 0.0
        avg_lat = 0.0
    else:
        agg_score = float(np.mean([c["raw_score"] for c in speech_chunks])) if speech_chunks else utt_score
        # Blend full-utterance score with chunk average for stable file verdict
        decision = "TARGET" if (0.5 * utt_score + 0.5 * agg_score) >= thr else "NON_TARGET"
        avg_lat = (
            float(np.mean([c["latency_ms"] for c in speech_chunks])) if speech_chunks else utt_lat_ms
        )

    return VerifyFileResponse(
        decision=decision,
        model_tier=model_tier,
        aggregate_score=round(agg_score, 4),
        utterance_score=round(utt_score, 4),
        threshold=round(thr, 4),
        avg_latency_ms=round(avg_lat, 2),
        speech_ratio=round(speech_ratio, 3),
        chunks=[ChunkVerdict(**c) for c in chunks],
        metadata={"duration_sec": round(wav.size / sr, 3)},
    )


@app.websocket("/ml/ws/verify")
async def ws_verify(ws: WebSocket) -> None:
    await ws.accept()
    try:
        init_raw = await ws.receive_text()
        init = json.loads(init_raw)
        target_vec = np.asarray(init["target_embedding"], dtype=np.float32).reshape(-1)
        model_tier = str(init.get("model_tier", "custom_tdnn"))
        pcm_format = str(init.get("pcm_format", "float32")).lower()
        model = REGISTRY.get(model_tier)
        thr = float(init["threshold"]) if init.get("threshold") is not None else model.default_threshold

        sr = int(CFG["audio"]["sample_rate"])
        rt_cfg = CFG["realtime"]
        session = RealtimeVerificationSession(
            model=model,
            target_embedding=target_vec,
            threshold=thr,
            sr=sr,
            window_sec=float(rt_cfg["window_sec"]),
            min_window_sec=float(rt_cfg["min_window_sec"]),
            hop_sec=float(rt_cfg["hop_sec"]),
            ema_alpha=float(rt_cfg["ema_alpha"]),
            hysteresis=float(rt_cfg["hysteresis"]),
            min_speech_ratio=float(CFG["vad"]["min_speech_ratio"]),
            silence_rms_db=float(rt_cfg["silence_rms_db"]),
        )
        await ws.send_json({"type": "ready", "model_tier": model_tier, "threshold": round(thr, 4)})

        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                ctrl = json.loads(msg["text"])
                if ctrl.get("type") == "threshold" and ctrl.get("value") is not None:
                    session.threshold = float(ctrl["value"])
                elif ctrl.get("type") == "reset":
                    session.reset()
                elif ctrl.get("type") == "stop":
                    last = session.flush()
                    if last is not None:
                        await ws.send_json({"type": "verdict", **last})
                    break
            elif msg.get("bytes") is not None:
                buf = msg["bytes"]
                if pcm_format == "int16":
                    pcm = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
                else:
                    pcm = np.frombuffer(buf, dtype="<f4").astype(np.float32)
                for ev in session.push_chunk(pcm):
                    await ws.send_json({"type": "verdict", **ev})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
            await ws.close(code=1011)
        except Exception:
            pass


@app.get("/ml/metrics")
def get_metrics() -> dict:
    metrics_path = resolve_path(CFG["paths"]["metrics_file"])
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not generated yet. Run src/evaluate.py.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


class DatasetEnrollRequest(BaseModel):
    speaker_id: str


def _dataset_test_dir() -> Path:
    raw_test = resolve_path(CFG["dataset"]["librispeech_dir"]) / "test-clean"
    if raw_test.exists() and any(raw_test.iterdir()):
        return raw_test
    return resolve_path("data/samples")


@app.get("/ml/dataset-speakers")
def list_dataset_speakers() -> dict:
    test_dir = _dataset_test_dir()
    if not test_dir.exists():
        return {"speakers": []}

    items: list[dict] = []
    for spk_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        flacs = sorted(spk_dir.rglob("*.flac"))
        if not flacs:
            continue
        items.append(
            {
                "speaker_id": spk_dir.name,
                "label": f"LibriSpeech_{spk_dir.name}",
                "clip_count": len(flacs),
                "sample_clip": flacs[0].name,
            }
        )
    return {"speakers": items}


@app.post("/ml/enroll-dataset", response_model=EnrollResponse)
def enroll_dataset_speaker(req: DatasetEnrollRequest) -> EnrollResponse:
    speaker_id = req.speaker_id.strip()
    if not speaker_id or "/" in speaker_id or "\\" in speaker_id or ".." in speaker_id:
        raise HTTPException(status_code=400, detail="Invalid speaker_id.")

    test_dir = _dataset_test_dir().resolve()
    if not test_dir.exists():
        raise HTTPException(status_code=404, detail="LibriSpeech test-clean directory not found.")

    spk_dir = (test_dir / speaker_id).resolve()
    if spk_dir.parent != test_dir or not spk_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Dataset speaker '{speaker_id}' not found.")

    flacs = sorted(spk_dir.rglob("*.flac"))
    if not flacs:
        raise HTTPException(status_code=404, detail=f"No FLAC clips found for speaker '{speaker_id}'.")

    sr = int(CFG["audio"]["sample_rate"])
    min_voiced = float(CFG["enrollment"]["min_voiced_sec"])
    chosen_wav: np.ndarray | None = None
    chosen_quality: dict | None = None

    for flac in flacs:
        try:
            wav = load_audio(flac, target_sr=sr)
        except Exception:
            continue
        q = validate_enrollment_audio(
            wav,
            sr=sr,
            min_voiced_sec=min_voiced,
            clip_threshold=float(CFG["enrollment"]["clip_threshold"]),
            max_clip_ratio=float(CFG["enrollment"]["max_clip_ratio"]),
        )
        if q["status"] == "AUDIO_OK":
            chosen_wav = wav
            chosen_quality = q
            break

    if chosen_wav is None or chosen_quality is None:
        raise HTTPException(
            status_code=422,
            detail=f"No clip with sufficient voiced speech found for speaker '{speaker_id}'.",
        )

    if not REGISTRY.models:
        REGISTRY.load_all(include_pretrained=True, allow_pretrained_download=True)

    embeddings: dict[str, list[float]] = {}
    for mid, model in REGISTRY.models.items():
        emb = model.embed(chosen_wav, sr=sr)
        embeddings[mid] = [round(float(v), 6) for v in emb.tolist()]

    return EnrollResponse(
        quality=EnrollmentQuality(**chosen_quality),
        embeddings=embeddings,
        waveform_peaks=compute_waveform_peaks(chosen_wav, n_bars=120),
        models_used=list(embeddings.keys()),
    )
