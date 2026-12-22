"""FastAPI microservice integration tests."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from ml_service.main import app


def test_health_and_samples_endpoints():
    client = TestClient(app)
    r = client.get("/ml/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert isinstance(body["models"], list) and len(body["models"]) == 3

    rs = client.get("/ml/samples")
    assert rs.status_code == 200
    assert "samples" in rs.json()


def test_detect_image_validation_and_inference():
    client = TestClient(app)
    # Empty upload rejected
    r_empty = client.post("/ml/detect-image", files={"image": ("empty.jpg", b"", "image/jpeg")})
    assert r_empty.status_code == 400

    # Corrupt upload rejected
    r_bad = client.post("/ml/detect-image", files={"image": ("bad.jpg", b"notanimage", "image/jpeg")})
    assert r_bad.status_code == 400

    # Valid synthetic vehicle image succeeds with classical_cv (always available)
    img = np.full((320, 480, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (150, 180), (330, 228), (242, 242, 240), -1)
    cv2.rectangle(img, (150, 180), (330, 228), (20, 20, 20), 2)
    cv2.putText(img, "MH12DE1434", (158, 214), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 15), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    # Valid synthetic vehicle image succeeds with an available loaded tier
    health = client.get("/ml/health").json()
    avail = [m["id"] for m in health["models"] if m["available"]]
    assert len(avail) >= 1
    chosen = "custom_yolo_crnn" if "custom_yolo_crnn" in avail else avail[0]

    r_ok = client.post(
        "/ml/detect-image",
        files={"image": ("plate.jpg", buf.tobytes(), "image/jpeg")},
        data={"tier": chosen, "enable_rectify": "true", "enable_lighting": "true"},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert "annotated_image_b64" in data
    assert "timings_ms" in data
    assert data["timings_ms"]["total_ms"] >= 0
