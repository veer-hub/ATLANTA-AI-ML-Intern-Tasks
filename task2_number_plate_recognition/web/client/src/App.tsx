import { useCallback, useEffect, useState } from "react";
import { BarChart3, History, Moon, ScanLine, Sun } from "lucide-react";
import { AuditLogTab } from "./components/AuditLogTab";
import { BenchmarksTab } from "./components/BenchmarksTab";
import { WorkbenchTab } from "./components/WorkbenchTab";
import { AuditSighting, HealthData, MetricsPayload, SampleItem } from "./types";

type Tab = "workbench" | "benchmarks" | "audit";

export default function App() {
  const [tab, setTab] = useState<Tab>("workbench");
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [health, setHealth] = useState<HealthData | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [sightings, setSightings] = useState<AuditSighting[]>([]);
  const [storageMode, setStorageMode] = useState("unknown");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const fetchSightings = useCallback(
    async (filters?: { q?: string; formatType?: string; state?: string; tier?: string }) => {
      try {
        const params = new URLSearchParams();
        if (filters?.q) params.set("q", filters.q);
        if (filters?.formatType) params.set("formatType", filters.formatType);
        if (filters?.state) params.set("state", filters.state);
        if (filters?.tier) params.set("tier", filters.tier);
        const resp = await fetch(`/api/sightings?${params.toString()}`);
        if (!resp.ok) return;
        const data = await resp.json();
        setStorageMode(data.storage || "unknown");
        setSightings(data.items || []);
      } catch (_err) {
        // ignore transient network errors
      }
    },
    []
  );

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((d) => {
        setHealth(d);
        setStorageMode(d.storage || "unknown");
      })
      .catch(() => setHealth(null));

    fetch("/api/samples")
      .then((r) => r.json())
      .then((d) => setSamples(d.samples || []))
      .catch(() => setSamples([]));

    fetch("/api/metrics")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setMetrics(d))
      .catch(() => setMetrics(null));

    fetchSightings();
  }, [fetchSightings]);

  const handleDelete = async (id: string) => {
    await fetch(`/api/sightings/${id}`, { method: "DELETE" });
    fetchSightings();
  };

  const mlOk = health?.mlService?.status === "ok";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">
              <ScanLine size={19} />
            </div>
            <div>
              <h1>ATLANTA ANPR Console</h1>
              <p>Task 2 · Indian HSRP, BH-Series & Global Plate Recognition</p>
            </div>
          </div>

          <nav className="tabs">
            <button
              className={`tab-btn ${tab === "workbench" ? "active" : ""}`}
              onClick={() => setTab("workbench")}
            >
              <ScanLine size={15} /> Workbench
            </button>
            <button
              className={`tab-btn ${tab === "benchmarks" ? "active" : ""}`}
              onClick={() => setTab("benchmarks")}
            >
              <BarChart3 size={15} /> Benchmarks
            </button>
            <button
              className={`tab-btn ${tab === "audit" ? "active" : ""}`}
              onClick={() => {
                setTab("audit");
                fetchSightings();
              }}
            >
              <History size={15} /> Sightings Log
            </button>
          </nav>

          <div className="status-group">
            <span className="status-pill">
              <span className={`dot ${mlOk ? "ok" : "err"}`} />
              {mlOk ? `ML: ${health?.mlService?.device?.toUpperCase() || "OK"}` : "ML Offline"}
            </span>
            <span className="status-pill">
              <span className={`dot ${storageMode === "mongodb" ? "ok" : ""}`} />
              {storageMode === "mongodb" ? "MongoDB" : "JSON Fallback"}
            </span>
            <button
              className="icon-btn"
              title="Toggle dark/light theme"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
            </button>
          </div>
        </div>
      </header>

      <main className="main-wrap">
        {tab === "workbench" && (
          <WorkbenchTab
            models={health?.mlService?.models || []}
            samples={samples}
            onSightingSaved={() => fetchSightings()}
          />
        )}
        {tab === "benchmarks" && <BenchmarksTab metrics={metrics} />}
        {tab === "audit" && (
          <AuditLogTab
            items={sightings}
            storageMode={storageMode}
            onRefresh={fetchSightings}
            onDelete={handleDelete}
          />
        )}
      </main>
    </div>
  );
}
