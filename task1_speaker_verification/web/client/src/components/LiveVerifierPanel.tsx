import { useEffect, useRef, useState } from "react";
import { Activity, FileAudio, Mic, Play, Square, Upload } from "lucide-react";
import {
  decodeAudioFileTo16k,
  MicPCMStreamer,
  TARGET_SAMPLE_RATE,
} from "../lib/audioRecorder";
import { ScoreTimelineCanvas } from "./ScoreTimelineCanvas";
import type {
  Decision,
  ModelMeta,
  SpeakerProfile,
  VerdictEvent,
  VerifyFileResult,
} from "../types";

interface LiveVerifierPanelProps {
  speaker: SpeakerProfile | null;
  speakers: SpeakerProfile[];
  onSelectSpeaker: (id: string) => void;
  models: ModelMeta[];
  onSessionFinished: () => void;
}

export function LiveVerifierPanel({
  speaker,
  speakers,
  onSelectSpeaker,
  models,
  onSessionFinished,
}: LiveVerifierPanelProps) {
  const [modelTier, setModelTier] = useState<string>("custom_tdnn");
  const [threshold, setThreshold] = useState<number>(0.68);
  const [mode, setMode] = useState<"idle" | "live_mic" | "file_stream">("idle");
  const [events, setEvents] = useState<VerdictEvent[]>([]);
  const [latestWave, setLatestWave] = useState<Float32Array | null>(null);
  const [statusMsg, setStatusMsg] = useState<string>("");
  const [fileBusy, setFileBusy] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);
  const micRef = useRef<MicPCMStreamer | null>(null);
  const streamTimerRef = useRef<number | null>(null);
  const streamFileRef = useRef<HTMLInputElement | null>(null);
  const singleFileRef = useRef<HTMLInputElement | null>(null);

  // Sync default threshold when model list loads or model switches
  useEffect(() => {
    const ready = models.filter((m) => m.ready);
    if (ready.length > 0 && !ready.some((m) => m.id === modelTier)) {
      const def = ready.find((m) => m.is_default) || ready[0];
      setModelTier(def.id);
      setThreshold(def.threshold);
      return;
    }
    const meta = ready.find((m) => m.id === modelTier);
    if (meta) setThreshold(meta.threshold);
  }, [modelTier, models]);

  // Live threshold update over open WebSocket
  useEffect(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "threshold", value: threshold }));
    }
  }, [threshold]);

  useEffect(() => {
    return () => {
      stopStreaming();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const stopStreaming = async () => {
    if (streamTimerRef.current !== null) {
      window.clearInterval(streamTimerRef.current);
      streamTimerRef.current = null;
    }
    if (micRef.current) {
      await micRef.current.stop();
      micRef.current = null;
    }
    if (wsRef.current) {
      try {
        if (wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ type: "stop" }));
        }
        wsRef.current.close();
      } catch {
        // ignore
      }
      wsRef.current = null;
    }
    if (mode !== "idle") {
      setMode("idle");
      onSessionFinished();
    }
  };

  const openSocket = (
    targetSpeaker: SpeakerProfile,
    streamMode: "live_mic" | "file_stream",
    sourceLabel: string
  ): Promise<WebSocket> => {
    return new Promise((resolve, reject) => {
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const params = new URLSearchParams({
        model: modelTier,
        threshold: String(threshold),
        mode: streamMode,
        source: sourceLabel,
      });
      const ws = new WebSocket(`${proto}//${window.location.host}/ws/verify/${targetSpeaker.id}?${params}`);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data));
          if (msg.type === "ready") {
            resolve(ws);
          } else if (msg.type === "verdict") {
            setEvents((prev) => [...prev, msg as VerdictEvent]);
          } else if (msg.type === "error") {
            setStatusMsg(`Stream error: ${msg.message}`);
            reject(new Error(msg.message));
          }
        } catch {
          // ignore malformed
        }
      };
      ws.onerror = () => {
        setStatusMsg("WebSocket connection failed. Ensure Express (:5000) and FastAPI (:8000) are running.");
        reject(new Error("WebSocket error"));
      };
      ws.onclose = () => {
        if (streamTimerRef.current !== null) {
          window.clearInterval(streamTimerRef.current);
          streamTimerRef.current = null;
        }
        setMode("idle");
        onSessionFinished();
      };
    });
  };

  const startLiveMic = async () => {
    if (!speaker) {
      setStatusMsg("Select or enroll a target speaker first.");
      return;
    }
    setEvents([]);
    setStatusMsg("Connecting live microphone stream...");
    try {
      const ws = await openSocket(speaker, "live_mic", "browser_microphone");
      const mic = new MicPCMStreamer();
      micRef.current = mic;
      await mic.start((pcm) => {
        setLatestWave(pcm);
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(pcm.buffer);
        }
      });
      setMode("live_mic");
      setStatusMsg("Streaming live microphone (16 kHz mono PCM) -> FastAPI WebSocket.");
    } catch (err) {
      setStatusMsg((err as Error).message);
      await stopStreaming();
    }
  };

  const startSimulatedFileStream = async (file: File | undefined) => {
    if (!file) return;
    if (!speaker) {
      setStatusMsg("Select or enroll a target speaker first.");
      return;
    }
    await stopStreaming();
    setEvents([]);
    setStatusMsg(`Decoding ${file.name} to 16 kHz PCM for simulated real-time stream...`);
    try {
      const pcm = await decodeAudioFileTo16k(file);
      const ws = await openSocket(speaker, "file_stream", file.name);
      setMode("file_stream");
      setStatusMsg(`Streaming ${file.name} (${(pcm.length / TARGET_SAMPLE_RATE).toFixed(1)}s) at 1x real-time pace...`);

      const chunkSamples = Math.floor(TARGET_SAMPLE_RATE * 0.25); // 250 ms
      let cursor = 0;

      streamTimerRef.current = window.setInterval(() => {
        if (ws.readyState !== WebSocket.OPEN) {
          if (streamTimerRef.current !== null) window.clearInterval(streamTimerRef.current);
          return;
        }
        if (cursor >= pcm.length) {
          if (streamTimerRef.current !== null) {
            window.clearInterval(streamTimerRef.current);
            streamTimerRef.current = null;
          }
          ws.send(JSON.stringify({ type: "stop" }));
          window.setTimeout(() => {
            ws.close();
            setMode("idle");
            setStatusMsg(`Finished streaming ${file.name}. Session logged to audit history.`);
            onSessionFinished();
          }, 250);
          return;
        }
        const slice = pcm.slice(cursor, Math.min(pcm.length, cursor + chunkSamples));
        cursor += chunkSamples;
        setLatestWave(slice);
        ws.send(slice.buffer);
      }, 250);
    } catch (err) {
      setStatusMsg(`Simulated stream failed: ${(err as Error).message}`);
      setMode("idle");
    }
  };

  const handleSingleFileVerify = async (file: File | undefined) => {
    if (!file) return;
    if (!speaker) {
      setStatusMsg("Select or enroll a target speaker first.");
      return;
    }
    await stopStreaming();
    setFileBusy(true);
    setEvents([]);
    setStatusMsg(`Verifying ${file.name}...`);
    try {
      const form = new FormData();
      form.append("audio", file, file.name);
      form.append("speakerId", speaker.id);
      form.append("modelTier", modelTier);
      form.append("threshold", String(threshold));

      const resp = await fetch("/api/verify/file", { method: "POST", body: form });
      const payload = await resp.json();
      if (!resp.ok) {
        setStatusMsg(payload.error || "Verification failed.");
        return;
      }
      const res: VerifyFileResult = payload.result;
      setEvents(res.chunks);
      const pcm = await decodeAudioFileTo16k(file).catch(() => null);
      if (pcm) setLatestWave(pcm.slice(0, Math.min(pcm.length, 4096)));
      setStatusMsg(
        `Verified ${file.name}: ${res.decision} (utt ${(res.utterance_score * 100).toFixed(1)}%, avg chunk ${(res.aggregate_score * 100).toFixed(1)}%).`
      );
      onSessionFinished();
    } catch (err) {
      setStatusMsg((err as Error).message);
    } finally {
      setFileBusy(false);
    }
  };

  const last = events.length > 0 ? events[events.length - 1] : null;
  const activeDecision: Decision = last ? last.decision : "SILENCE";
  const displayScore = last ? last.smoothed_score : 0;

  return (
    <div className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Activity size={14} /> 2. Real-Time Verification Console
        </h2>
        <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
          {speaker ? `ACTIVE TARGET: ${speaker.name}` : "NO SPEAKER SELECTED"}
        </span>
      </div>
      <div className="panel-body">
        <div className="control-grid">
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="target-speaker">Target Speaker</label>
            <select
              id="target-speaker"
              className="select"
              value={speaker?.id ?? ""}
              disabled={mode !== "idle" || speakers.length === 0}
              onChange={(e) => {
                if (e.target.value) onSelectSpeaker(e.target.value);
              }}
            >
              {speakers.length === 0 ? (
                <option value="">No speakers enrolled</option>
              ) : (
                speakers.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))
              )}
            </select>
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="model-tier">Model Tier</label>
            <select
              id="model-tier"
              className="select"
              value={modelTier}
              disabled={mode !== "idle"}
              onChange={(e) => setModelTier(e.target.value)}
            >
              {models
                .filter((m) => m.ready)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
            </select>
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="thr-slider">
              Decision Threshold <span className="mono">({threshold.toFixed(2)})</span>
            </label>
            <div className="slider-row" style={{ height: 36 }}>
              <input
                id="thr-slider"
                type="range"
                min={0.2}
                max={0.95}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </div>
          </div>
        </div>

        <div className="btn-row" style={{ marginBottom: 14 }}>
          {mode === "idle" ? (
            <button
              type="button"
              className="btn btn-primary"
              onClick={startLiveMic}
              disabled={!speaker || fileBusy}
            >
              <Mic size={13} /> Start Live Mic Stream
            </button>
          ) : (
            <button type="button" className="btn btn-danger" onClick={stopStreaming}>
              <Square size={13} /> Stop Stream
            </button>
          )}

          <button
            type="button"
            className="btn"
            onClick={() => streamFileRef.current?.click()}
            disabled={!speaker || mode !== "idle" || fileBusy}
          >
            <Play size={13} /> Simulate Real-Time File Stream
          </button>
          <input
            ref={streamFileRef}
            className="file-input-hidden"
            type="file"
            accept=".wav,.flac,audio/wav,audio/flac"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              startSimulatedFileStream(f);
            }}
          />

          <button
            type="button"
            className="btn"
            onClick={() => singleFileRef.current?.click()}
            disabled={!speaker || mode !== "idle" || fileBusy}
          >
            <Upload size={13} /> Single-Clip Check
          </button>
          <input
            ref={singleFileRef}
            className="file-input-hidden"
            type="file"
            accept=".wav,.flac,audio/wav,audio/flac"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              handleSingleFileVerify(f);
            }}
          />
        </div>

        <div className={`verdict-header ${last ? activeDecision : ""}`}>
          <div>
            <div className="verdict-eyebrow">
              {mode === "live_mic"
                ? "LIVE MICROPHONE STREAM"
                : mode === "file_stream"
                ? "SIMULATED REAL-TIME STREAM"
                : "DECISION READOUT"}
            </div>
            <div className={`verdict-label ${last ? activeDecision : ""}`}>
              {!last
                ? "READY — AWAITING AUDIO"
                : activeDecision === "TARGET"
                ? "TARGET SPEAKER"
                : activeDecision === "NON_TARGET"
                ? "NON-TARGET SPEAKER"
                : "SILENCE / NO SPEECH"}
            </div>
          </div>
          <div className="verdict-score">
            <div className="verdict-eyebrow">EMA SCORE</div>
            <div className="verdict-score-num">{last ? displayScore.toFixed(3) : "—"}</div>
          </div>
        </div>

        <div className="telemetry-grid">
          <div className="telemetry-cell">
            <div className="telemetry-key">Raw Score</div>
            <div className="telemetry-val">{last ? last.raw_score.toFixed(3) : "—"}</div>
          </div>
          <div className="telemetry-cell">
            <div className="telemetry-key">VAD Speech</div>
            <div className="telemetry-val">
              {last ? `${Math.round(last.speech_ratio * 100)}%` : "—"}
            </div>
          </div>
          <div className="telemetry-cell">
            <div className="telemetry-key">Input Level</div>
            <div className="telemetry-val">{last ? `${last.rms_db.toFixed(1)} dB` : "—"}</div>
          </div>
          <div className="telemetry-cell">
            <div className="telemetry-key">Infer Latency</div>
            <div className="telemetry-val">
              {last ? `${last.latency_ms.toFixed(1)} ms` : "—"}
            </div>
          </div>
        </div>

        <ScoreTimelineCanvas events={events} threshold={threshold} waveform={latestWave} />

        {statusMsg && (
          <div className="callout" style={{ marginTop: 0, marginBottom: 14 }}>
            <FileAudio size={12} style={{ verticalAlign: "-2px", marginRight: 6 }} />
            {statusMsg}
          </div>
        )}

        <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", marginBottom: 6 }}>
          CHUNK VERDICT LOG ({events.length} frames)
        </div>
        <div className="chunk-log">
          <table className="data-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Decision</th>
                <th>Smoothed</th>
                <th>Raw</th>
                <th>VAD</th>
                <th>RMS</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {events.length === 0 ? (
                <tr>
                  <td colSpan={7} style={{ color: "var(--ink-faint)", textAlign: "center" }}>
                    No audio chunks processed yet.
                  </td>
                </tr>
              ) : (
                [...events]
                  .reverse()
                  .slice(0, 30)
                  .map((ev, idx) => (
                    <tr key={`${ev.timestamp_sec}-${idx}`}>
                      <td className="mono">{ev.timestamp_sec.toFixed(2)}s</td>
                      <td>
                        <span className={`badge ${ev.decision}`}>{ev.decision}</span>
                      </td>
                      <td className="mono">{ev.smoothed_score.toFixed(3)}</td>
                      <td className="mono">{ev.raw_score.toFixed(3)}</td>
                      <td className="mono">{Math.round(ev.speech_ratio * 100)}%</td>
                      <td className="mono">{ev.rms_db.toFixed(1)} dB</td>
                      <td className="mono">{ev.latency_ms.toFixed(1)} ms</td>
                    </tr>
                  ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
