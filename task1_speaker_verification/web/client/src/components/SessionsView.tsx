import { History, RefreshCw } from "lucide-react";
import type { VerificationSessionRecord } from "../types";

interface SessionsViewProps {
  sessions: VerificationSessionRecord[];
  storage: string;
  onRefresh: () => void;
}

export function SessionsView({ sessions, storage, onRefresh }: SessionsViewProps) {
  return (
    <div className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <History size={14} /> Verification Audit Log ({storage})
        </h2>
        <button type="button" className="btn btn-sm" onClick={onRefresh}>
          <RefreshCw size={12} /> Refresh
        </button>
      </div>
      <div className="panel-body" style={{ padding: 0 }}>
        <table className="data-table">
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Target Speaker</th>
              <th>Mode</th>
              <th>Model Tier</th>
              <th>Verdict</th>
              <th>Avg Score</th>
              <th>Threshold</th>
              <th>Latency</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {sessions.length === 0 ? (
              <tr>
                <td colSpan={9} style={{ textAlign: "center", color: "var(--ink-faint)", padding: 20 }}>
                  No verification sessions recorded yet.
                </td>
              </tr>
            ) : (
              sessions.map((s) => (
                <tr key={s.id}>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {new Date(s.createdAt).toLocaleString()}
                  </td>
                  <td style={{ fontWeight: 500 }}>{s.speakerName}</td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {s.mode}
                  </td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {s.modelTier}
                  </td>
                  <td>
                    <span className={`badge ${s.finalDecision}`}>{s.finalDecision}</span>
                  </td>
                  <td className="mono">{s.avgScore.toFixed(3)}</td>
                  <td className="mono">{s.threshold.toFixed(2)}</td>
                  <td className="mono">{s.avgLatencyMs.toFixed(1)} ms</td>
                  <td className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                    {s.sourceLabel || "—"}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
