import { useEffect, useRef, useState } from "react";
import { Camera, Film, Image as ImageIcon, Loader2, Play, Square, Upload } from "lucide-react";
import {
  DetectImageResponse,
  ModelMeta,
  PlateDetection,
  ProcessVideoResponse,
  SampleItem,
  SightingRecord,
} from "../types";
import { PlateBadge } from "./PlateBadge";

interface Props {
  models: ModelMeta[];
  samples: SampleItem[];
  onSightingSaved: () => void;
}

type Mode = "image" | "video" | "webcam";

export function WorkbenchTab({ models, samples, onSightingSaved }: Props) {
  const [mode, setMode] = useState<Mode>("image");
  const [tier, setTier] = useState("custom_yolo_crnn");
  const [enableRectify, setEnableRectify] = useState(true);
  const [enableLighting, setEnableLighting] = useState(true);
  const [enableGrammar, setEnableGrammar] = useState(true);
  const [confThresh, setConfThresh] = useState(0.25);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [imageResult, setImageResult] = useState<DetectImageResponse | null>(null);
  const [videoResult, setVideoResult] = useState<ProcessVideoResponse | null>(null);

  // Webcam state
  const [camActive, setCamActive] = useState(false);
  const [camPlates, setCamPlates] = useState<PlateDetection[]>([]);
  const [camSightings, setCamSightings] = useState<SightingRecord[]>([]);
  const [camLatency, setCamLatency] = useState<number>(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const firstAvail = models.find((m) => m.available);
    if (firstAvail && !models.some((m) => m.id === tier && m.available)) {
      setTier(firstAvail.id);
    }
  }, [models, tier]);

  useEffect(() => {
    return () => {
      stopWebcam();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleFilePick = (file: File | null) => {
    if (!file) return;
    setSelectedFile(file);
    setError(null);
    setImageResult(null);
    setVideoResult(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
  };

  const loadSample = async (sample: SampleItem) => {
    setError(null);
    setLoading(true);
    try {
      const resp = await fetch(sample.url);
      if (!resp.ok) throw new Error(`Failed to fetch sample ${sample.name}`);
      const blob = await resp.blob();
      const mime = sample.kind === "video" ? "video/mp4" : "image/jpeg";
      const file = new File([blob], sample.name, { type: mime });
      setMode(sample.kind);
      handleFilePick(file);
      if (sample.kind === "image") {
        await runImageDetect(file);
      } else {
        await runVideoDetect(file);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sample load failed");
    } finally {
      setLoading(false);
    }
  };

  const runImageDetect = async (fileArg?: File) => {
    const file = fileArg || selectedFile;
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("image", file);
      form.append("tier", tier);
      form.append("enable_rectify", String(enableRectify));
      form.append("enable_lighting", String(enableLighting));
      form.append("enable_grammar", String(enableGrammar));
      form.append("conf_thresh", String(confThresh));
      const resp = await fetch("/api/detect/image", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Detection request failed");
      setImageResult(data);
      onSightingSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference failed");
    } finally {
      setLoading(false);
    }
  };

  const runVideoDetect = async (fileArg?: File) => {
    const file = fileArg || selectedFile;
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("video", file);
      form.append("tier", tier);
      form.append("enable_rectify", String(enableRectify));
      form.append("enable_lighting", String(enableLighting));
      form.append("enable_grammar", String(enableGrammar));
      form.append("conf_thresh", String(confThresh));
      const resp = await fetch("/api/detect/video", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Video processing failed");
      setVideoResult(data);
      onSightingSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Video processing failed");
    } finally {
      setLoading(false);
    }
  };

  const startWebcam = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}/ws/stream`);
      wsRef.current = ws;
      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            type: "config",
            tier,
            enable_rectify: enableRectify,
            enable_lighting: enableLighting,
            enable_grammar: enableGrammar,
            conf_thresh: confThresh,
          })
        );
        timerRef.current = window.setInterval(() => {
          const v = videoRef.current;
          const c = canvasRef.current;
          if (!v || !c || ws.readyState !== WebSocket.OPEN || v.videoWidth === 0) return;
          c.width = v.videoWidth;
          c.height = v.videoHeight;
          const ctx = c.getContext("2d");
          if (!ctx) return;
          ctx.drawImage(v, 0, 0, c.width, c.height);
          const dataUrl = c.toDataURL("image/jpeg", 0.72);
          ws.send(JSON.stringify({ type: "frame", data: dataUrl }));
        }, 280);
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "result") {
          setCamPlates(msg.plates || []);
          setCamLatency(msg.timings_ms?.total_ms || 0);
          if ((msg.confirmed_sightings || []).length > 0) {
            setCamSightings((prev) => [...msg.confirmed_sightings, ...prev].slice(0, 20));
            onSightingSaved();
          }
        }
      };
      ws.onerror = () => setError("WebSocket stream connection failed");
      setCamActive(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not access webcam");
    }
  };

  const stopWebcam = () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCamActive(false);
    setCamPlates([]);
  };

  const imageSamples = samples.filter((s) => s.kind === "image");
  const videoSamples = samples.filter((s) => s.kind === "video");

  return (
    <div className="grid-workbench">
      {/* Left Control Rail */}
      <aside className="card">
        <div className="card-title">Input Source</div>
        <div className="mode-row">
          <button
            className={`mode-btn ${mode === "image" ? "active" : ""}`}
            onClick={() => {
              stopWebcam();
              setMode("image");
              setError(null);
            }}
          >
            <ImageIcon size={16} /> Image
          </button>
          <button
            className={`mode-btn ${mode === "video" ? "active" : ""}`}
            onClick={() => {
              stopWebcam();
              setMode("video");
              setError(null);
            }}
          >
            <Film size={16} /> Video
          </button>
          <button
            className={`mode-btn ${mode === "webcam" ? "active" : ""}`}
            onClick={() => {
              setMode("webcam");
              setError(null);
            }}
          >
            <Camera size={16} /> Webcam
          </button>
        </div>

        <div className="field">
          <label htmlFor="tier-select">Model Pipeline Tier</label>
          <select
            id="tier-select"
            className="select"
            value={tier}
            onChange={(e) => setTier(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.id} value={m.id} disabled={!m.available}>
                {m.label} {!m.available ? "(unavailable)" : ""}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor="conf-range">
            Detection Confidence Threshold: <span className="mono">{confThresh.toFixed(2)}</span>
          </label>
          <input
            id="conf-range"
            type="range"
            min={0.1}
            max={0.8}
            step={0.05}
            value={confThresh}
            onChange={(e) => setConfThresh(Number(e.target.value))}
            style={{ width: "100%", accentColor: "var(--accent)" }}
          />
        </div>

        <div className="card-title" style={{ marginTop: 14 }}>Pipeline Stages</div>
        <div className="toggle-list">
          <label className="toggle-row">
            <span>Perspective & Skew Rectify</span>
            <input
              type="checkbox"
              checked={enableRectify}
              onChange={(e) => setEnableRectify(e.target.checked)}
            />
          </label>
          <label className="toggle-row">
            <span>Adaptive Gamma + LAB CLAHE</span>
            <input
              type="checkbox"
              checked={enableLighting}
              onChange={(e) => setEnableLighting(e.target.checked)}
            />
          </label>
          <label className="toggle-row">
            <span>Indian HSRP / BH Grammar Fix</span>
            <input
              type="checkbox"
              checked={enableGrammar}
              onChange={(e) => setEnableGrammar(e.target.checked)}
            />
          </label>
        </div>

        {mode !== "webcam" && (
          <>
            <input
              ref={fileInputRef}
              type="file"
              accept={mode === "image" ? "image/*" : "video/*"}
              style={{ display: "none" }}
              onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
            />
            <div className="dropzone" onClick={() => fileInputRef.current?.click()}>
              <Upload size={20} style={{ color: "var(--accent)" }} />
              <p>
                {selectedFile
                  ? selectedFile.name
                  : `Click to upload ${mode === "image" ? "JPG / PNG image" : "MP4 video clip"}`}
              </p>
            </div>
            <div style={{ marginTop: 12 }}>
              <button
                className="btn btn-primary"
                disabled={!selectedFile || loading}
                onClick={() => (mode === "image" ? runImageDetect() : runVideoDetect())}
              >
                {loading ? <Loader2 size={15} className="spin" /> : <Play size={15} />}
                {loading
                  ? mode === "image"
                    ? "Running ANPR..."
                    : "Processing Video..."
                  : mode === "image"
                    ? "Detect & Recognize"
                    : "Track & Recognize Video"}
              </button>
            </div>
          </>
        )}

        {mode === "webcam" && (
          <button
            className="btn btn-primary"
            onClick={camActive ? stopWebcam : startWebcam}
          >
            {camActive ? <Square size={15} /> : <Camera size={15} />}
            {camActive ? "Stop Live Stream" : "Start Live Webcam ANPR"}
          </button>
        )}

        {(imageSamples.length > 0 || videoSamples.length > 0) && (
          <div style={{ marginTop: 18 }}>
            <div className="card-title">Quick Load Samples</div>
            <div className="sample-chips">
              {imageSamples.map((s) => (
                <button
                  key={s.name}
                  className="chip"
                  disabled={loading}
                  onClick={() => loadSample(s)}
                >
                  {s.name.replace(".jpg", "")}
                </button>
              ))}
              {videoSamples.map((s) => (
                <button
                  key={s.name}
                  className="chip"
                  disabled={loading}
                  onClick={() => loadSample(s)}
                >
                  ▶ {s.name}
                </button>
              ))}
            </div>
          </div>
        )}
      </aside>

      {/* Right Stage Viewer + Inspector */}
      <section>
        {error && <div className="error-banner">{error}</div>}

        <div className="card">
          <div className="card-title">
            <span>
              {mode === "image"
                ? "Detection Output"
                : mode === "video"
                  ? "Tracked Video Output"
                  : "Live Webcam Stream"}
            </span>
            {mode === "webcam" && camActive && (
              <span className="meta-pill ok mono">{camLatency.toFixed(1)} ms / frame</span>
            )}
          </div>

          <div className="viewer-box">
            {mode === "image" && (
              imageResult ? (
                <img
                  src={`data:image/jpeg;base64,${imageResult.annotated_image_b64}`}
                  alt="Annotated ANPR detection"
                />
              ) : previewUrl ? (
                <img src={previewUrl} alt="Uploaded preview" />
              ) : (
                <div className="empty-state">
                  <ImageIcon size={36} style={{ opacity: 0.4 }} />
                  <p>Upload an image or click a quick-load Indian sample on the left to inspect every pipeline stage.</p>
                </div>
              )
            )}

            {mode === "video" && (
              videoResult?.annotated_video_url ? (
                <video src={videoResult.annotated_video_url} controls autoPlay muted loop />
              ) : previewUrl ? (
                <video src={previewUrl} controls muted />
              ) : (
                <div className="empty-state">
                  <Film size={36} style={{ opacity: 0.4 }} />
                  <p>Upload an MP4 or click ▶ demo_traffic_clip.mp4 to run multi-frame IoU tracking & consensus voting.</p>
                </div>
              )
            )}

            {mode === "webcam" && (
              <>
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{ display: camActive ? "block" : "none" }}
                />
                <canvas ref={canvasRef} style={{ display: "none" }} />
                {!camActive && (
                  <div className="empty-state">
                    <Camera size={36} style={{ opacity: 0.4 }} />
                    <p>Start the live webcam stream to detect & vote on plates in real time over WebSocket.</p>
                  </div>
                )}
              </>
            )}
          </div>

          {mode === "image" && imageResult && (
            <div className="latency-bar">
              <span>Detect: <b>{imageResult.timings_ms.detect_ms.toFixed(1)} ms</b></span>
              <span>Rectify & CLAHE: <b>{imageResult.timings_ms.rectify_ms.toFixed(1)} ms</b></span>
              <span>OCR: <b>{imageResult.timings_ms.ocr_ms.toFixed(1)} ms</b></span>
              <span>Total: <b>{imageResult.timings_ms.total_ms.toFixed(1)} ms</b></span>
              <span>Plates found: <b>{imageResult.plates.length}</b></span>
            </div>
          )}

          {mode === "video" && videoResult && (
            <div className="latency-bar">
              <span>Frames: <b>{videoResult.frames_processed}</b></span>
              <span>Duration: <b>{videoResult.duration_sec.toFixed(1)} s</b></span>
              <span>Avg / Frame: <b>{videoResult.avg_frame_ms.toFixed(1)} ms</b></span>
              <span>Unique Sightings: <b>{videoResult.sightings.length}</b></span>
            </div>
          )}
        </div>

        {/* Crop Pipeline Inspector for Image Mode */}
        {mode === "image" && imageResult && (
          <div style={{ marginTop: 16 }}>
            {imageResult.plates.length === 0 ? (
              <div className="card">
                <p style={{ margin: 0, color: "var(--text-muted)" }}>
                  No number plates detected above confidence {confThresh.toFixed(2)}. Try lowering the threshold or switching model tier.
                </p>
              </div>
            ) : (
              imageResult.plates.map((p, idx) => (
                <div key={`${p.final_text}-${idx}`} className="card" style={{ marginTop: idx > 0 ? 12 : 0 }}>
                  <div className="inspector-head">
                    <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                      <PlateBadge displayText={p.display_text} formatType={p.format_type} />
                      <span className="meta-pill ok mono">
                        {(p.combined_confidence * 100).toFixed(1)}% conf
                      </span>
                      {p.state_name && (
                        <span className="meta-pill info">{p.state_code} · {p.state_name}</span>
                      )}
                      {p.corrected && (
                        <span className="meta-pill warn mono">
                          Raw: {p.raw_text} → Fixed
                        </span>
                      )}
                    </div>
                    <div className="meta-pills">
                      <span className="meta-pill">Skew: {p.skew_angle_deg >= 0 ? "+" : ""}{p.skew_angle_deg}°</span>
                      <span className="meta-pill">Luma: {p.mean_luma}</span>
                      <span className={`meta-pill ${p.lighting_action === "normal" ? "" : "warn"}`}>
                        {p.lighting_action}
                      </span>
                      {p.is_two_line && <span className="meta-pill info">2-Line Split</span>}
                    </div>
                  </div>
                  <div className="crop-stages">
                    <div className="crop-stage">
                      <span>1. Raw Crop</span>
                      <img src={`data:image/jpeg;base64,${p.raw_crop_b64}`} alt="Raw crop" />
                    </div>
                    <div className="crop-stage">
                      <span>2. Perspective Rectified</span>
                      <img src={`data:image/jpeg;base64,${p.rectified_crop_b64}`} alt="Rectified crop" />
                    </div>
                    <div className="crop-stage">
                      <span>3. CLAHE Enhanced (OCR Input)</span>
                      <img src={`data:image/jpeg;base64,${p.enhanced_crop_b64}`} alt="Enhanced crop" />
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        )}

        {/* Consensus Sightings for Video Mode */}
        {mode === "video" && videoResult && (
          <div className="card" style={{ marginTop: 16 }}>
            <div className="card-title">Confirmed Vehicle Sightings (Temporal Voting)</div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Track</th>
                    <th>Crop</th>
                    <th>Plate</th>
                    <th>Format</th>
                    <th>State</th>
                    <th>Time Window</th>
                    <th>Votes</th>
                    <th>Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {videoResult.sightings.map((s) => (
                    <tr key={s.track_id}>
                      <td className="mono">#{s.track_id}</td>
                      <td>
                        {s.best_crop_b64 && (
                          <img className="crop-thumb" src={`data:image/jpeg;base64,${s.best_crop_b64}`} alt={s.display_plate} />
                        )}
                      </td>
                      <td>
                        <PlateBadge displayText={s.display_plate} formatType={s.format_type} small />
                      </td>
                      <td>{s.format_type}</td>
                      <td>{s.state_name || "—"}</td>
                      <td className="mono">{s.first_seen_sec}s – {s.last_seen_sec}s</td>
                      <td className="mono">{s.frame_count}</td>
                      <td className="mono">{(s.avg_confidence * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Live Webcam Detections */}
        {mode === "webcam" && (camPlates.length > 0 || camSightings.length > 0) && (
          <div className="card" style={{ marginTop: 16 }}>
            <div className="card-title">Live Detections & Confirmed Reads</div>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>
              {camPlates.map((p, i) => (
                <PlateBadge key={i} displayText={p.display_text} formatType={p.format_type} />
              ))}
            </div>
            {camSightings.length > 0 && (
              <div className="meta-pills">
                {camSightings.map((s, i) => (
                  <span key={`${s.track_id}-${i}`} className="meta-pill ok mono">
                    #{s.track_id} {s.display_plate} ({(s.avg_confidence * 100).toFixed(0)}%)
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
