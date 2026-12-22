"""Train Tier 2 YOLOv11n detector (GPU AMP + ONNX export) and Tier 1 classical char baseline."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path  # noqa: E402
from src.ocr.classical_ocr import train_classical_char_classifier  # noqa: E402


def main() -> None:
    cfg = load_config()
    det_cfg = cfg["detection"]
    seed = int(cfg["project"]["seed"])

    # 1. Train Tier 1 classical contour-OCR glyph classifier (<5 seconds)
    cls_out = resolve_path(cfg["paths"]["classical_char_clf"])
    print(f"[Tier 1] Training classical glyph classifier -> {cls_out}")
    train_classical_char_classifier(cls_out, seed=seed)
    print(f"  saved: {cls_out} ({cls_out.stat().st_size / 1024:.1f} KB)")

    # 2. Fine-tune Tier 2 YOLOv11n on RTX 3060 GPU
    import torch
    from ultralytics import YOLO

    data_yaml = resolve_path(cfg["dataset"]["detection_dir"]) / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Missing {data_yaml}. Run scripts/download_data.py first."
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[Tier 2] Fine-tuning YOLOv11n on device={device} ({data_yaml})")

    base_model = YOLO("yolo11n.pt")
    runs_dir = PROJECT_ROOT / "runs" / "detect"
    results = base_model.train(
        data=str(data_yaml),
        epochs=int(det_cfg["epochs"]),
        imgsz=int(det_cfg["imgsz"]),
        batch=int(det_cfg["batch_size"]),
        patience=int(det_cfg["patience"]),
        device=device,
        amp=True,
        workers=2,
        seed=seed,
        project=str(runs_dir),
        name="yolo11n_plate",
        exist_ok=True,
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.5,
        degrees=12.0,
        perspective=0.0005,
        scale=0.5,
        fliplr=0.0,  # Never flip license plates horizontally (would mirror characters)
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    out_pt = resolve_path(cfg["paths"]["yolo_pt"])
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)
    print(f"  copied best weights -> {out_pt} ({out_pt.stat().st_size / (1024 * 1024):.2f} MB)")

    # Export ONNX for lean CPU / Vercel serving
    out_onnx = resolve_path(cfg["paths"]["yolo_onnx"])
    try:
        trained = YOLO(str(out_pt))
        exported = trained.export(format="onnx", imgsz=int(det_cfg["imgsz"]), opset=17, simplify=False)
        exp_path = Path(exported)
        if exp_path.resolve() != out_onnx.resolve():
            shutil.copy2(exp_path, out_onnx)
        print(f"  exported ONNX -> {out_onnx} ({out_onnx.stat().st_size / (1024 * 1024):.2f} MB)")
    except Exception as exc:
        print(f"  [warn] YOLO ONNX export skipped: {exc}")

    # Save detector summary metadata
    summary_path = resolve_path(cfg["paths"]["reports_dir"]) / "detector_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    val_metrics = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        val_metrics = {k: round(float(v), 5) for k, v in results.results_dict.items()}
    summary_path.write_text(json.dumps({"val_metrics": val_metrics}, indent=2), encoding="utf-8")
    print(f"  saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
