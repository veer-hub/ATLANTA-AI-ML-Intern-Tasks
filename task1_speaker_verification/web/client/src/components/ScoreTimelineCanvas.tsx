import { useEffect, useRef } from "react";
import type { VerdictEvent } from "../types";

interface ScoreTimelineCanvasProps {
  events: VerdictEvent[];
  threshold: number;
  waveform: Float32Array | null;
  maxPoints?: number;
}

export function ScoreTimelineCanvas({
  events,
  threshold,
  waveform,
  maxPoints = 40,
}: ScoreTimelineCanvasProps) {
  const waveRef = useRef<HTMLCanvasElement | null>(null);
  const scoreRef = useRef<HTMLCanvasElement | null>(null);

  // Draw live waveform oscilloscope
  useEffect(() => {
    const canvas = waveRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = 760;
    const height = 74;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#faf9f6";
    ctx.fillRect(0, 0, width, height);

    // Midline
    ctx.strokeStyle = "#dfdfd9";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();

    if (!waveform || waveform.length === 0) {
      ctx.fillStyle = "#8a8880";
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillText("Awaiting 16 kHz PCM stream...", 12, height / 2 - 6);
      return;
    }

    ctx.strokeStyle = "#141412";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    const step = waveform.length / width;
    for (let x = 0; x < width; x++) {
      const idx = Math.min(waveform.length - 1, Math.floor(x * step));
      const amp = Math.max(-1, Math.min(1, waveform[idx] * 2.2));
      const y = height / 2 - amp * (height * 0.42);
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }, [waveform]);

  // Draw scrolling similarity vs threshold chart
  useEffect(() => {
    const canvas = scoreRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = 760;
    const height = 190;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const padL = 38;
    const padR = 14;
    const padT = 12;
    const padB = 22;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const yFor = (val: number) => padT + (1 - Math.max(0, Math.min(1, val))) * plotH;

    ctx.fillStyle = "#faf9f6";
    ctx.fillRect(0, 0, width, height);

    // Subtle target zone above threshold
    const thrY = yFor(threshold);
    ctx.fillStyle = "rgba(21, 128, 61, 0.06)";
    ctx.fillRect(padL, padT, plotW, Math.max(0, thrY - padT));

    // Horizontal grid lines
    ctx.strokeStyle = "#e7e5e0";
    ctx.lineWidth = 1;
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#8a8880";
    for (const tick of [0.0, 0.25, 0.5, 0.75, 1.0]) {
      const y = yFor(tick);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillText(tick.toFixed(2), 4, y + 3);
    }

    // Threshold dashed line
    ctx.save();
    ctx.strokeStyle = "#141412";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, thrY);
    ctx.lineTo(padL + plotW, thrY);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#141412";
    ctx.fillText(`thr ${threshold.toFixed(2)}`, padL + plotW - 56, Math.max(padT + 10, thrY - 5));

    const visible = events.slice(-maxPoints);
    if (visible.length === 0) {
      ctx.fillStyle = "#8a8880";
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillText("No verification frames yet.", padL + 12, padT + plotH / 2);
      return;
    }

    const xFor = (idx: number) =>
      visible.length === 1
        ? padL + plotW / 2
        : padL + (idx / Math.max(1, visible.length - 1)) * plotW;

    // Raw score thin line
    ctx.strokeStyle = "rgba(92, 92, 86, 0.45)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    visible.forEach((ev, i) => {
      const x = xFor(i);
      const y = yFor(ev.raw_score);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Smoothed EMA score bold line
    ctx.strokeStyle = "#141412";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    visible.forEach((ev, i) => {
      const x = xFor(i);
      const y = yFor(ev.smoothed_score);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Verdict markers
    visible.forEach((ev, i) => {
      const x = xFor(i);
      const y = yFor(ev.smoothed_score);
      ctx.beginPath();
      ctx.arc(x, y, 3.6, 0, Math.PI * 2);
      ctx.fillStyle =
        ev.decision === "TARGET"
          ? "#15803d"
          : ev.decision === "NON_TARGET"
          ? "#b91c1c"
          : "#78716c";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    // Bottom time markers
    const first = visible[0];
    const last = visible[visible.length - 1];
    ctx.fillStyle = "#8a8880";
    ctx.fillText(`${first.timestamp_sec.toFixed(1)}s`, padL, height - 6);
    ctx.fillText(`${last.timestamp_sec.toFixed(1)}s`, padL + plotW - 36, height - 6);
  }, [events, threshold, maxPoints]);

  return (
    <>
      <div className="canvas-box">
        <div className="canvas-caption">
          <span>INPUT WAVEFORM (16 kHz MONO PCM)</span>
          <span>RING BUFFER: 2.0s WINDOW / 0.5s HOP</span>
        </div>
        <canvas ref={waveRef} />
      </div>
      <div className="canvas-box">
        <div className="canvas-caption">
          <span>SIMILARITY SCORE TIMELINE (EMA + RAW)</span>
          <span>GREEN = TARGET | RED = NON-TARGET | GREY = SILENCE</span>
        </div>
        <canvas ref={scoreRef} />
      </div>
    </>
  );
}
