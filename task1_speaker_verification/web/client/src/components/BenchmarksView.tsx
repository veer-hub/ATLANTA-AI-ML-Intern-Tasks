import { useEffect, useState } from "react";
import { BarChart3, Terminal } from "lucide-react";
import type { BenchmarksPayload } from "../types";

export function BenchmarksView() {
  const [data, setData] = useState<BenchmarksPayload | null>(null);
  const [error, setError] = useState<string>("");

  useEffect(() => {
    fetch("/api/benchmarks")
      .then(async (r) => {
        if (!r.ok) throw new Error("Benchmark metrics not generated yet.");
        return (await r.json()) as BenchmarksPayload;
      })
      .then(setData)
      .catch((e: Error) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="panel">
        <div className="panel-body">
          <div className="callout warn">{error}</div>
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="panel">
        <div className="panel-body mono">Loading evaluation metrics...</div>
      </div>
    );
  }

  const orderedIds = ["classical_baseline", "custom_tdnn", "pretrained_onnx"].filter(
    (id) => data.models[id]
  );

  return (
    <div>
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <BarChart3 size={14} /> 3-Tier Evaluation on Strictly Unseen Speakers
          </h2>
          <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
            {data.dataset.name} {data.dataset.eval_split} · n={data.dataset.num_test_trials} trials
          </span>
        </div>
        <div className="panel-body" style={{ padding: 0 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model Tier</th>
                <th>Threshold</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>ROC-AUC</th>
                <th>EER</th>
                <th>CPU Latency</th>
                <th>GPU Latency</th>
              </tr>
            </thead>
            <tbody>
              {orderedIds.map((id) => {
                const m = data.models[id];
                return (
                  <tr key={id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{m.label}</div>
                      <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                        {m.description}
                      </div>
                    </td>
                    <td className="mono">{m.threshold.toFixed(3)}</td>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {(m.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="mono">{m.precision.toFixed(4)}</td>
                    <td className="mono">{m.recall.toFixed(4)}</td>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {m.f1.toFixed(4)}
                    </td>
                    <td className="mono">{m.roc_auc.toFixed(4)}</td>
                    <td className="mono">{m.eer_percent.toFixed(2)}%</td>
                    <td className="mono">
                      {m.avg_latency_ms_cpu !== null ? `${m.avg_latency_ms_cpu.toFixed(1)} ms` : "—"}
                    </td>
                    <td className="mono">
                      {m.avg_latency_ms_gpu !== null ? `${m.avg_latency_ms_gpu.toFixed(1)} ms` : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="figures-grid">
        {data.figures.map((fname) => (
          <div key={fname} className="figure-card">
            <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", marginBottom: 8 }}>
              {fname}
            </div>
            <img src={`/api/figures/${fname}`} alt={fname} />
          </div>
        ))}
      </div>

      <div className="panel" style={{ marginTop: 16 }}>
        <div className="panel-header">
          <h2 className="panel-title">
            <Terminal size={14} /> Direct API Integration
          </h2>
          <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
            FastAPI Swagger UI: http://localhost:8000/docs
          </span>
        </div>
        <div className="panel-body">
          <pre className="code-block">{`# 1. Enroll a target speaker (returns quality gate + embeddings for all 3 tiers)
curl -X POST http://localhost:5000/api/speakers/enroll \\
  -F "name=Speaker_A" \\
  -F "audio=@reference.wav"

# 2. Verify a probe clip against an enrolled MongoDB speaker profile
curl -X POST http://localhost:5000/api/verify/file \\
  -F "speakerId=<SPEAKER_ID>" \\
  -F "modelTier=custom_tdnn" \\
  -F "audio=@incoming.wav"

# 3. Live real-time WebSocket stream (16 kHz mono float32 PCM frames)
ws://localhost:5000/ws/verify/<SPEAKER_ID>?model=custom_tdnn&mode=live_mic`}</pre>
        </div>
      </div>
    </div>
  );
}
