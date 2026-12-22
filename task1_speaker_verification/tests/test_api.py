"""FastAPI REST + WebSocket integration tests using TestClient."""

from __future__ import annotations

import io
import json

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from ml_service import main as api_main


def _wav_bytes(freq: float = 160.0, dur: float = 3.2, sr: int = 16000) -> bytes:
    t = np.linspace(0, dur, int(dur * sr), endpoint=False, dtype=np.float32)
    sig = 0.35 * (np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * 2 * freq * t))
    sig *= 0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_health_enroll_verify_and_ws() -> None:
    with TestClient(api_main.app) as client:
        r = client.get("/ml/health")
        assert r.status_code == 200
        health = r.json()
        assert health["status"] == "ok"
        assert len(health["models"]) >= 1

        # Enroll with valid speech-like WAV
        wav_b = _wav_bytes(freq=150.0, dur=3.2)
        r_en = client.post(
            "/ml/enroll",
            files={"audio": ("ref.wav", wav_b, "audio/wav")},
        )
        assert r_en.status_code == 200
        en_data = r_en.json()
        assert en_data["quality"]["status"] == "AUDIO_OK"
        assert len(en_data["waveform_peaks"]) == 120
        model_id = en_data["models_used"][0]
        target_emb = en_data["embeddings"][model_id]

        # Reject too-short clip
        r_short = client.post(
            "/ml/enroll",
            files={"audio": ("short.wav", _wav_bytes(dur=0.5), "audio/wav")},
        )
        assert r_short.status_code == 422

        # Verify file endpoint
        r_ver = client.post(
            "/ml/verify",
            files={"audio": ("probe.wav", wav_b, "audio/wav")},
            data={
                "target_embedding": json.dumps(target_emb),
                "model_tier": model_id,
            },
        )
        assert r_ver.status_code == 200
        ver_data = r_ver.json()
        assert ver_data["decision"] in {"TARGET", "NON_TARGET", "SILENCE"}
        assert len(ver_data["chunks"]) >= 1

        # WebSocket streaming endpoint
        with client.websocket_connect("/ml/ws/verify") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "target_embedding": target_emb,
                        "model_tier": model_id,
                        "pcm_format": "float32",
                    }
                )
            )
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
            pcm = (0.35 * np.sin(2 * np.pi * 150.0 * t)).astype("<f4")
            ws.send_bytes(pcm.tobytes())
            verdict = ws.receive_json()
            assert verdict["type"] == "verdict"
            assert verdict["decision"] in {"TARGET", "NON_TARGET", "SILENCE"}
            ws.send_text(json.dumps({"type": "stop"}))


def test_dataset_speakers_and_enroll_validation() -> None:
    with TestClient(api_main.app) as client:
        r_list = client.get("/ml/dataset-speakers")
        assert r_list.status_code == 200
        speakers = r_list.json()["speakers"]
        assert isinstance(speakers, list)

        # Reject path traversal and missing speaker IDs
        r_bad = client.post("/ml/enroll-dataset", json={"speaker_id": "../secret"})
        assert r_bad.status_code == 400

        r_miss = client.post("/ml/enroll-dataset", json={"speaker_id": "nonexistent_999999"})
        assert r_miss.status_code == 404

        if speakers:
            spk_id = speakers[0]["speaker_id"]
            r_en = client.post("/ml/enroll-dataset", json={"speaker_id": spk_id})
            assert r_en.status_code == 200
            payload = r_en.json()
            assert payload["quality"]["status"] == "AUDIO_OK"
            assert len(payload["waveform_peaks"]) == 120
            assert len(payload["models_used"]) >= 1
