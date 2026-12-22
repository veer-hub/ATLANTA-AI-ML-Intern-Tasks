import { useEffect, useMemo, useRef, useState } from "react";
import { Mic, Square, Trash2, Upload, UserCheck } from "lucide-react";
import { MicWavRecorder } from "../lib/audioRecorder";
import type {
  DatasetSpeakerOption,
  EnrollmentQuality,
  SpeakerProfile,
} from "../types";

const CUSTOM_OPTION = "__custom__";
const DATASET_PREFIX = "dataset:";
const ENROLLED_PREFIX = "enrolled:";

interface EnrollmentPanelProps {
  speakers: SpeakerProfile[];
  datasetSpeakers: DatasetSpeakerOption[];
  selectedSpeakerId: string | null;
  onSelectSpeaker: (id: string) => void;
  onEnrolled: (speaker: SpeakerProfile) => void;
  onDeleted: (id: string) => void;
}

export function EnrollmentPanel({
  speakers,
  datasetSpeakers,
  selectedSpeakerId,
  onSelectSpeaker,
  onEnrolled,
  onDeleted,
}: EnrollmentPanelProps) {
  const [labelChoice, setLabelChoice] = useState<string>(CUSTOM_OPTION);
  const [customName, setCustomName] = useState("");
  const [notes, setNotes] = useState("");
  const [recording, setRecording] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const [recRms, setRecRms] = useState(0);
  const [pendingBlob, setPendingBlob] = useState<Blob | null>(null);
  const [pendingName, setPendingName] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<{
    kind: "ok" | "err" | "warn";
    text: string;
    quality?: EnrollmentQuality;
  } | null>(null);

  const recorderRef = useRef<MicWavRecorder | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const initializedDefaultRef = useRef(false);

  const enrolledLabels = useMemo(
    () => Array.from(new Set(speakers.map((s) => s.name))),
    [speakers]
  );

  // Default dropdown to the first available dataset speaker once loaded
  useEffect(() => {
    if (!initializedDefaultRef.current && datasetSpeakers.length > 0) {
      initializedDefaultRef.current = true;
      setLabelChoice(`${DATASET_PREFIX}${datasetSpeakers[0].speaker_id}`);
    }
  }, [datasetSpeakers]);

  const selectedDatasetSpeaker = useMemo(() => {
    if (!labelChoice.startsWith(DATASET_PREFIX)) return null;
    const id = labelChoice.slice(DATASET_PREFIX.length);
    return datasetSpeakers.find((d) => d.speaker_id === id) ?? null;
  }, [labelChoice, datasetSpeakers]);

  const resolvedName = useMemo(() => {
    if (labelChoice === CUSTOM_OPTION) return customName.trim();
    if (labelChoice.startsWith(ENROLLED_PREFIX)) {
      return labelChoice.slice(ENROLLED_PREFIX.length).trim();
    }
    if (selectedDatasetSpeaker) return selectedDatasetSpeaker.label;
    return "";
  }, [labelChoice, customName, selectedDatasetSpeaker]);

  const canEnrollFromDataset = Boolean(!pendingBlob && selectedDatasetSpeaker);

  const handleToggleRecord = async () => {
    setFeedback(null);
    if (!recording) {
      try {
        const rec = new MicWavRecorder();
        recorderRef.current = rec;
        setPendingBlob(null);
        setRecSec(0);
        setRecRms(0);
        await rec.start((rms, elapsed) => {
          setRecRms(rms);
          setRecSec(elapsed);
        });
        setRecording(true);
      } catch (err) {
        setFeedback({
          kind: "err",
          text: `Microphone unavailable: ${(err as Error).message}`,
        });
      }
    } else if (recorderRef.current) {
      const { blob, durationSec } = await recorderRef.current.stop();
      setRecording(false);
      setRecRms(0);
      setPendingBlob(blob);
      setPendingName(`mic_enroll_${durationSec.toFixed(1)}s.wav`);
      setFeedback({
        kind: durationSec >= 2.5 ? "ok" : "warn",
        text: `Captured ${durationSec.toFixed(1)}s (16 kHz mono WAV). Ready to enroll.`,
      });
    }
  };

  const handleFilePick = (file: File | undefined) => {
    if (!file) return;
    setFeedback(null);
    setPendingBlob(file);
    setPendingName(file.name);
    if (labelChoice === CUSTOM_OPTION && !customName.trim()) {
      setCustomName(file.name.replace(/\.[^.]+$/, "").slice(0, 32));
    }
  };

  const handleEnroll = async () => {
    if (!resolvedName) {
      setFeedback({ kind: "err", text: "Select or enter a speaker label before enrolling." });
      return;
    }
    if (!pendingBlob && !selectedDatasetSpeaker) {
      setFeedback({
        kind: "err",
        text: "Choose a dataset speaker label, record reference speech, or upload a WAV/FLAC file.",
      });
      return;
    }

    setBusy(true);
    setFeedback(null);
    try {
      const form = new FormData();
      form.append("name", resolvedName);
      form.append(
        "notes",
        notes.trim() ||
          (!pendingBlob && selectedDatasetSpeaker
            ? `Enrolled from test-clean speaker ${selectedDatasetSpeaker.speaker_id}`
            : "")
      );
      if (pendingBlob) {
        form.append("audio", pendingBlob, pendingName || "enroll.wav");
      } else if (selectedDatasetSpeaker) {
        form.append("datasetSpeakerId", selectedDatasetSpeaker.speaker_id);
      }

      const resp = await fetch("/api/speakers/enroll", {
        method: "POST",
        body: form,
      });
      const payload = await resp.json();
      if (!resp.ok) {
        setFeedback({
          kind: "err",
          text: payload.error || "Enrollment rejected by quality gate.",
          quality: payload.quality,
        });
        return;
      }

      onEnrolled(payload.speaker);
      setFeedback({
        kind: "ok",
        text: `${payload.speaker.name} enrolled (${payload.speaker.quality.voiced_sec.toFixed(1)}s voiced).`,
        quality: payload.speaker.quality,
      });
      setCustomName("");
      setNotes("");
      setPendingBlob(null);
      setPendingName("");
    } catch (err) {
      setFeedback({ kind: "err", text: (err as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      const resp = await fetch(`/api/speakers/${id}`, { method: "DELETE" });
      if (resp.ok) {
        onDeleted(id);
      }
    } catch {
      // handled silently
    }
  };

  return (
    <div className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <UserCheck size={14} /> 1. Target Speaker Enrollment
        </h2>
        <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
          {speakers.length} stored
        </span>
      </div>
      <div className="panel-body">
        <div className="field">
          <label htmlFor="spk-label-select">Speaker Label</label>
          <select
            id="spk-label-select"
            className="select"
            value={labelChoice}
            disabled={busy || recording}
            onChange={(e) => {
              setLabelChoice(e.target.value);
              setFeedback(null);
            }}
          >
            <option value={CUSTOM_OPTION}>Custom speaker label...</option>
            {enrolledLabels.length > 0 && (
              <optgroup label="Enrolled Speaker Labels">
                {enrolledLabels.map((lbl) => (
                  <option key={`enr-${lbl}`} value={`${ENROLLED_PREFIX}${lbl}`}>
                    {lbl}
                  </option>
                ))}
              </optgroup>
            )}
            {datasetSpeakers.length > 0 && (
              <optgroup label="Available Dataset Speakers (LibriSpeech test-clean)">
                {datasetSpeakers.map((d) => (
                  <option key={d.speaker_id} value={`${DATASET_PREFIX}${d.speaker_id}`}>
                    {d.label} ({d.clip_count} clips)
                  </option>
                ))}
              </optgroup>
            )}
          </select>
        </div>

        {labelChoice === CUSTOM_OPTION && (
          <div className="field">
            <label htmlFor="spk-name">Custom Speaker Name</label>
            <input
              id="spk-name"
              className="input"
              placeholder="e.g. Target_A or MyVoice"
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
            />
          </div>
        )}
        <div className="field">
          <label htmlFor="spk-notes">Notes (Optional)</label>
          <input
            id="spk-notes"
            className="input"
            placeholder="Mic / environment / test ID"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </div>

        <div className="btn-row" style={{ marginBottom: 10 }}>
          <button
            type="button"
            className={`btn ${recording ? "btn-danger" : ""}`}
            style={{ flex: 1 }}
            onClick={handleToggleRecord}
            disabled={busy}
          >
            {recording ? <Square size={13} /> : <Mic size={13} />}
            {recording ? `Stop (${recSec.toFixed(1)}s)` : "Record Mic"}
          </button>
          <button
            type="button"
            className="btn"
            style={{ flex: 1 }}
            onClick={() => fileRef.current?.click()}
            disabled={busy || recording}
          >
            <Upload size={13} /> Upload WAV/FLAC
          </button>
          <input
            ref={fileRef}
            className="file-input-hidden"
            type="file"
            accept=".wav,.flac,audio/wav,audio/flac"
            onChange={(e) => handleFilePick(e.target.files?.[0])}
          />
        </div>

        {recording && (
          <div style={{ marginBottom: 10 }}>
            <div className="mono" style={{ fontSize: 11, display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
              <span>REC 16kHz MONO</span>
              <span>{recSec.toFixed(1)}s / 5.0s rec.</span>
            </div>
            <div className="meter-track">
              <div
                className={`meter-fill ${recSec >= 2.5 ? "target" : ""}`}
                style={{ width: `${Math.min(100, (recRms * 500))}%` }}
              />
            </div>
          </div>
        )}

        {pendingBlob && !recording && (
          <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", marginBottom: 8 }}>
            Source ready: {pendingName}
          </div>
        )}

        <button
          type="button"
          className="btn btn-primary btn-full"
          onClick={handleEnroll}
          disabled={busy || recording || (!pendingBlob && !canEnrollFromDataset)}
        >
          {busy
            ? "Extracting Embeddings..."
            : pendingBlob
            ? "Enroll Target Profile"
            : canEnrollFromDataset
            ? "Enroll Dataset Speaker"
            : "Enroll Target Profile"}
        </button>

        {feedback && (
          <div className={`callout ${feedback.kind}`}>
            <div>{feedback.text}</div>
            {feedback.quality && (
              <div className="mono" style={{ marginTop: 4, fontSize: 11 }}>
                {feedback.quality.status} · voiced {feedback.quality.voiced_sec.toFixed(1)}s ·
                ratio {(feedback.quality.speech_ratio * 100).toFixed(0)}% · SNR~
                {feedback.quality.snr_proxy_db.toFixed(1)} dB
              </div>
            )}
          </div>
        )}

        <div className="section-divider" />

        <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", marginBottom: 8 }}>
          ENROLLED PROFILES (MONGODB)
        </div>
        {speakers.length === 0 ? (
          <div className="callout">No target speakers enrolled yet.</div>
        ) : (
          <div className="profile-list">
            {speakers.map((s) => {
              const selected = s.id === selectedSpeakerId;
              return (
                <div
                  key={s.id}
                  className={`profile-card ${selected ? "selected" : ""}`}
                  onClick={() => onSelectSpeaker(s.id)}
                >
                  <div className="profile-top">
                    <span className="profile-name">{s.name}</span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      title="Delete profile"
                      onClick={(e) => handleDelete(s.id, e)}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                  <div className="profile-meta">
                    {s.quality?.voiced_sec?.toFixed(1) ?? "?"}s voiced ·{" "}
                    {s.quality?.status ?? "AUDIO_OK"} · {s.modelsAvailable.length} tiers
                  </div>
                  {s.waveformPeaks?.length > 0 && (
                    <div className="mini-wave">
                      {s.waveformPeaks.slice(0, 48).map((v, i) => (
                        <span
                          key={i}
                          className="mini-wave-bar"
                          style={{ height: `${Math.max(10, Math.round(v * 100))}%` }}
                        />
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
