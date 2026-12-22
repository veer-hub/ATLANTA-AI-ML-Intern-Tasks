"""Standalone ANPR CLI for images, folders, video files, and live webcams."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.registry import ANPRRegistry, draw_predictions  # noqa: E402
from src.pipeline.video_engine import VideoANPRTracker  # noqa: E402


def _find_ffmpeg() -> str | None:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    cand = Path(r"C:\Program Files\WinGet\Links\ffmpeg.exe")
    return str(cand) if cand.exists() else None


def _transcode_h264(raw_mp4: Path, final_mp4: Path) -> Path:
    ff = _find_ffmpeg()
    if not ff:
        if raw_mp4 != final_mp4:
            shutil.move(str(raw_mp4), str(final_mp4))
        return final_mp4
    tmp = final_mp4.with_suffix(".h264.mp4")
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
                str(tmp),
            ],
            check=True,
        )
        raw_mp4.unlink(missing_ok=True)
        shutil.move(str(tmp), str(final_mp4))
    except subprocess.CalledProcessError:
        tmp.unlink(missing_ok=True)
        if raw_mp4 != final_mp4:
            shutil.move(str(raw_mp4), str(final_mp4))
    return final_mp4


def _serialize_plates(res) -> list[dict]:
    return [
        {
            "bbox": p.bbox,
            "raw_text": p.raw_text,
            "final_text": p.final_text,
            "display_text": p.display_text,
            "format_type": p.format_type,
            "is_valid": p.is_valid,
            "state_code": p.state_code,
            "state_name": p.state_name,
            "det_confidence": p.det_confidence,
            "ocr_confidence": p.ocr_confidence,
            "combined_confidence": p.combined_confidence,
            "skew_angle_deg": p.skew_angle_deg,
            "mean_luma": p.mean_luma,
            "lighting_action": p.lighting_action,
            "is_two_line": p.is_two_line,
        }
        for p in res.plates
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="ATLANTA Task 2 — ANPR CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image")
    group.add_argument("--dir", type=str, help="Folder of images")
    group.add_argument("--video", type=str, help="Path to an input video file")
    group.add_argument("--webcam", type=int, help="Webcam device index (e.g. 0)")

    parser.add_argument(
        "--tier",
        choices=["custom_yolo_crnn", "pretrained_onnx", "classical_cv"],
        default="custom_yolo_crnn",
    )
    parser.add_argument("--prefer-onnx", action="store_true")
    parser.add_argument("--no-rectify", action="store_true")
    parser.add_argument("--no-lighting", action="store_true")
    parser.add_argument("--no-grammar", action="store_true")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--save-image", type=str, default=None)
    parser.add_argument("--save-video", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    parser.add_argument("--save-csv", type=str, default=None)
    args = parser.parse_args()

    registry = ANPRRegistry()
    registry.load_all(prefer_onnx=args.prefer_onnx, include_pretrained=(args.tier == "pretrained_onnx"))

    en_rect = not args.no_rectify
    en_light = not args.no_lighting
    en_gram = not args.no_grammar

    if args.image:
        img_p = Path(args.image)
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_p}")
        res = registry.predict_image(bgr, tier=args.tier, enable_rectify=en_rect, enable_lighting=en_light, enable_grammar=en_gram, conf_thresh=args.conf)
        payload = {
            "source": str(img_p),
            "tier": res.tier,
            "latency_ms": {"detect": res.detect_ms, "rectify": res.rectify_ms, "ocr": res.ocr_ms, "total": res.total_ms},
            "plates": _serialize_plates(res),
        }
        print(json.dumps(payload, indent=2))
        if args.save_image:
            out_p = Path(args.save_image)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), draw_predictions(bgr, res.plates))
        if args.save_json:
            Path(args.save_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return

    if args.dir:
        folder = Path(args.dir)
        imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        all_out = []
        for img_p in imgs:
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            res = registry.predict_image(bgr, tier=args.tier, enable_rectify=en_rect, enable_lighting=en_light, enable_grammar=en_gram, conf_thresh=args.conf)
            all_out.append({"source": str(img_p), "total_ms": res.total_ms, "plates": _serialize_plates(res)})
            print(f"{img_p.name}: {[p.display_text for p in res.plates]} ({res.total_ms:.1f} ms)")
        if args.save_json:
            Path(args.save_json).write_text(json.dumps(all_out, indent=2), encoding="utf-8")
        return

    if args.video:
        vid_p = Path(args.video)
        cap = cv2.VideoCapture(str(vid_p))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {vid_p}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        tmp_mp4 = None
        final_mp4 = Path(args.save_video) if args.save_video else None
        if final_mp4:
            final_mp4.parent.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = final_mp4.with_suffix(".raw.mp4")
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        tracker = VideoANPRTracker(
            iou_thresh=float(registry.cfg["tracker"]["iou_thresh"]),
            max_missed=int(registry.cfg["tracker"]["max_missed"]),
            min_votes=int(registry.cfg["tracker"]["min_votes"]),
        )
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = frame_idx / fps
            res = registry.predict_image(frame, tier=args.tier, enable_rectify=en_rect, enable_lighting=en_light, enable_grammar=en_gram, conf_thresh=args.conf)
            tracker.update(res.plates, ts)
            if writer is not None:
                writer.write(draw_predictions(frame, res.plates))
            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
            if tmp_mp4 and final_mp4:
                _transcode_h264(tmp_mp4, final_mp4)
                print(f"Saved annotated video -> {final_mp4}")

        sightings = tracker.finalize()
        rows = [
            {
                "track_id": s.track_id,
                "first_seen_sec": s.first_seen_sec,
                "last_seen_sec": s.last_seen_sec,
                "frames": s.frame_count,
                "plate": s.consensus_plate,
                "display_plate": s.display_plate,
                "format_type": s.format_type,
                "state_code": s.state_code,
                "avg_confidence": s.avg_confidence,
            }
            for s in sightings
        ]
        print(f"Processed {frame_idx} frames -> {len(rows)} unique plate sightings:")
        print(json.dumps(rows, indent=2))
        if args.save_json:
            Path(args.save_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if args.save_csv and rows:
            with Path(args.save_csv).open("w", newline="", encoding="utf-8") as fh:
                cw = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                cw.writeheader()
                cw.writerows(rows)
        return

    # Live webcam mode
    cap = cv2.VideoCapture(args.webcam)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.webcam}")
    tracker = VideoANPRTracker()
    frame_idx = 0
    print("Press 'q' in preview window to exit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = registry.predict_image(frame, tier=args.tier, enable_rectify=en_rect, enable_lighting=en_light, enable_grammar=en_gram, conf_thresh=args.conf)
        newly = tracker.update(res.plates, frame_idx / 15.0)
        for s in newly:
            print(f"[CONFIRMED #{s.track_id}] {s.display_plate} ({s.format_type}, {s.avg_confidence * 100:.0f}%)")
        cv2.imshow("ATLANTA Task 2 — Live ANPR", draw_predictions(frame, res.plates))
        frame_idx += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
