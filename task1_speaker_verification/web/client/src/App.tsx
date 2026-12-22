import { useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, History } from "lucide-react";
import { BenchmarksView } from "./components/BenchmarksView";
import { EnrollmentPanel } from "./components/EnrollmentPanel";
import { LiveVerifierPanel } from "./components/LiveVerifierPanel";
import { SessionsView } from "./components/SessionsView";
import type {
  DatasetSpeakerOption,
  HealthStatus,
  SpeakerProfile,
  VerificationSessionRecord,
} from "./types";

type Tab = "workbench" | "benchmarks" | "sessions";

export default function App() {
  const [tab, setTab] = useState<Tab>("workbench");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [speakers, setSpeakers] = useState<SpeakerProfile[]>([]);
  const [datasetSpeakers, setDatasetSpeakers] = useState<DatasetSpeakerOption[]>([]);
  const [selectedSpeakerId, setSelectedSpeakerId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<VerificationSessionRecord[]>([]);
  const [storage, setStorage] = useState<string>("mongodb");

  const fetchHealth = useCallback(async () => {
    try {
      const r = await fetch("/api/health");
      if (r.ok) {
        const data = (await r.json()) as HealthStatus;
        setHealth(data);
        setStorage(data.storage);
      }
    } catch {
      setHealth(null);
    }
  }, []);

  const fetchSpeakers = useCallback(async () => {
    try {
      const r = await fetch("/api/speakers");
      if (!r.ok) return;
      const data = await r.json();
      setStorage(data.storage || "mongodb");
      const list: SpeakerProfile[] = data.speakers || [];
      setSpeakers(list);
      setSelectedSpeakerId((prev) =>
        prev && list.some((s) => s.id === prev) ? prev : list[0]?.id ?? null
      );
    } catch {
      // ignore initial offline error
    }
  }, []);

  const fetchSessions = useCallback(async () => {
    try {
      const r = await fetch("/api/sessions");
      if (!r.ok) return;
      const data = await r.json();
      setSessions(data.sessions || []);
    } catch {
      // ignore
    }
  }, []);

  const fetchDatasetSpeakers = useCallback(async () => {
    try {
      const r = await fetch("/api/speakers/available");
      if (!r.ok) return;
      const data = await r.json();
      setDatasetSpeakers(data.datasetSpeakers || []);
    } catch {
      // ignore if offline
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    fetchSpeakers();
    fetchDatasetSpeakers();
    fetchSessions();
  }, [fetchHealth, fetchSpeakers, fetchDatasetSpeakers, fetchSessions]);

  const selectedSpeaker = speakers.find((s) => s.id === selectedSpeakerId) ?? null;
  const mlOnline = health?.mlService?.status === "ok";
  const dbOnline = health?.storage === "mongodb";

  return (
    <div className="console-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">A1</div>
            <span className="brand-title">ATLANTA Audio Lab</span>
            <span className="brand-sub">Speaker Verification Console</span>
          </div>

          <nav className="nav-tabs" aria-label="Console Views">
            <button
              type="button"
              className={`nav-tab ${tab === "workbench" ? "active" : ""}`}
              onClick={() => setTab("workbench")}
            >
              <Activity size={14} /> Workbench
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === "benchmarks" ? "active" : ""}`}
              onClick={() => setTab("benchmarks")}
            >
              <BarChart3 size={14} /> Benchmarks
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === "sessions" ? "active" : ""}`}
              onClick={() => {
                setTab("sessions");
                fetchSessions();
              }}
            >
              <History size={14} /> Audit Log
            </button>
          </nav>

          <div className="status-strip">
            <span className="status-chip">
              <span className={`status-dot ${mlOnline ? "ok" : "err"}`} />
              ML:{mlOnline ? (health?.mlService.device || "cpu").toUpperCase() : "OFF"}
            </span>
            <span className="status-chip">
              <span className={`status-dot ${dbOnline ? "ok" : ""}`} />
              DB:{health ? health.storage.toUpperCase() : "OFF"}
            </span>
          </div>
        </div>
      </header>

      <main className="main-content">
        {tab === "workbench" && (
          <div className="workbench-grid">
            <EnrollmentPanel
              speakers={speakers}
              datasetSpeakers={datasetSpeakers}
              selectedSpeakerId={selectedSpeakerId}
              onSelectSpeaker={setSelectedSpeakerId}
              onEnrolled={(spk) => {
                setSpeakers((prev) => [spk, ...prev]);
                setSelectedSpeakerId(spk.id);
              }}
              onDeleted={(id) => {
                setSpeakers((prev) => {
                  const next = prev.filter((s) => s.id !== id);
                  if (selectedSpeakerId === id) {
                    setSelectedSpeakerId(next[0]?.id ?? null);
                  }
                  return next;
                });
              }}
            />
            <LiveVerifierPanel
              speaker={selectedSpeaker}
              speakers={speakers}
              onSelectSpeaker={setSelectedSpeakerId}
              models={health?.mlService?.models ?? []}
              onSessionFinished={fetchSessions}
            />
          </div>
        )}

        {tab === "benchmarks" && <BenchmarksView />}

        {tab === "sessions" && (
          <SessionsView
            sessions={sessions}
            storage={storage}
            onRefresh={fetchSessions}
          />
        )}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>ATLANTA — AI &amp; ML Intern Practical Task 1 (Speaker Verification)</span>
          <span>16 kHz Mono · 40 MFCC+Δ+ΔΔ · VAD + Ring Buffer + EMA · MERN + FastAPI</span>
        </div>
      </footer>
    </div>
  );
}
