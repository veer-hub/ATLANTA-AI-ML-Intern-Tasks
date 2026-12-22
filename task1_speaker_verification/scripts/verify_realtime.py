"""Standalone CLI for live microphone or simulated real-time file verification."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.audio.preprocess import load_audio, validate_enrollment_audio
from src.config import load_config
from src.models.registry import ModelRegistry
from src.realtime.engine import RealtimeVerificationSession


def _format_event(ev: dict) -> str:
    score = ev["smoothed_score"]
    decision = ev["decision"]
    bar_len = 24
    filled = int(round(max(0.0, min(1.0, score)) * bar_len))
    bar = "#" * filled + "-" * (bar_len - filled)
    return (
        f"[{ev['timestamp_sec']:6.2f}s] [{bar}] {score:.3f} (raw {ev['raw_score']:.3f} | "
        f"thr {ev['threshold']:.2f}) | {decision:<10} | "
        f"VAD {ev['speech_ratio'] * 100:4.0f}% | {ev['rms_db']:6.1f} dB | {ev['latency_ms']:5.1f} ms"
    )


def _record_mic(duration_sec: float, sr: int) -> np.ndarray:
    import sounddevice as sd

    print(f"[mic] Recording {duration_sec:.1f}s at {sr} Hz... Speak now.")
    audio = sd.rec(int(duration_sec * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print("[mic] Recording complete.")
    return audio.reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time speaker verification CLI.")
    enroll_grp = parser.add_mutually_exclusive_group(required=True)
    enroll_grp.add_argument("--enroll", type=str, help="Reference WAV/FLAC path for target speaker.")
    enroll_grp.add_argument("--enroll-mic", action="store_true", help="Record target speaker from mic.")
    parser.add_argument("--duration", type=float, default=6.0, help="Mic enrollment duration (seconds).")
    parser.add_argument(
        "--source",
        type=str,
        default="mic",
        help="'mic' for live microphone stream, or path to WAV/FLAC file.",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Pace file streaming at 1x real-time cadence.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="custom_tdnn",
        choices=["custom_tdnn", "classical_baseline", "pretrained_onnx"],
        help="Model tier to use.",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override decision threshold.")
    args = parser.parse_args()

    cfg = load_config()
    sr = int(cfg["audio"]["sample_rate"])
    rt_cfg = cfg["realtime"]

    registry = ModelRegistry()
    registry.load_all()
    model = registry.get(args.model)
    threshold = args.threshold if args.threshold is not None else model.default_threshold
    print(f"[model] {model.label} | threshold={threshold:.3f}")

    # Enroll target speaker
    if args.enroll_mic:
        ref_wav = _record_mic(args.duration, sr)
    else:
        ref_wav = load_audio(args.enroll, target_sr=sr)

    quality = validate_enrollment_audio(
        ref_wav,
        sr=sr,
        min_voiced_sec=float(cfg["enrollment"]["min_voiced_sec"]),
    )
    print(f"[enroll] status={quality['status']} | {quality['message']}")
    target_emb = model.embed(ref_wav, sr=sr)

    session = RealtimeVerificationSession(
        model=model,
        target_embedding=target_emb,
        threshold=threshold,
        sr=sr,
        window_sec=float(rt_cfg["window_sec"]),
        min_window_sec=float(rt_cfg["min_window_sec"]),
        hop_sec=float(rt_cfg["hop_sec"]),
        ema_alpha=float(rt_cfg["ema_alpha"]),
        hysteresis=float(rt_cfg["hysteresis"]),
        min_speech_ratio=float(cfg["vad"]["min_speech_ratio"]),
        silence_rms_db=float(rt_cfg["silence_rms_db"]),
    )

    if args.source.lower() == "mic":
        import sounddevice as sd

        print("[stream] Live microphone verification started. Press Ctrl+C to stop.")
        chunk_samples = int(0.25 * sr)

        def _callback(indata, frames, time_info, status):
            del frames, time_info
            if status:
                print(f"[audio-warn] {status}", file=sys.stderr)
            events = session.push_chunk(indata[:, 0].astype(np.float32))
            for ev in events:
                print(_format_event(ev), flush=True)

        try:
            with sd.InputStream(
                samplerate=sr,
                channels=1,
                dtype="float32",
                blocksize=chunk_samples,
                callback=_callback,
            ):
                while True:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n[stream] Stopped.")
    else:
        wav = load_audio(args.source, target_sr=sr)
        chunk_sec = 0.25
        chunk_samples = int(chunk_sec * sr)
        print(f"[stream] Processing {args.source} ({wav.size / sr:.2f}s)...")
        events: list[dict] = []
        for start in range(0, wav.size, chunk_samples):
            chunk = wav[start : start + chunk_samples]
            t0 = time.perf_counter()
            emitted = session.push_chunk(chunk)
            for ev in emitted:
                events.append(ev)
                print(_format_event(ev), flush=True)
            if args.realtime:
                elapsed = time.perf_counter() - t0
                sleep_time = max(0.0, chunk_sec - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        if not events:
            last = session.flush()
            if last is not None:
                events.append(last)
                print(_format_event(last), flush=True)

        speech_events = [e for e in events if e["decision"] != "SILENCE"]
        if speech_events:
            avg_score = float(np.mean([e["raw_score"] for e in speech_events]))
            verdict = "TARGET" if avg_score >= threshold else "NON_TARGET"
            print(f"[summary] verdict={verdict} | avg_score={avg_score:.4f} | chunks={len(speech_events)}")
        else:
            print("[summary] verdict=SILENCE | No active speech detected.")


if __name__ == "__main__":
    main()
