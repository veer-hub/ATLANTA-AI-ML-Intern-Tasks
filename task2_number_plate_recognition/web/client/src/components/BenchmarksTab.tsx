import { useState } from "react";
import { MetricsPayload } from "../types";

interface Props {
  metrics: MetricsPayload | null;
}

const TIER_NAMES: Record<string, string> = {
  classical_cv: "Tier 1 · Classical OpenCV",
  custom_yolo_crnn: "Tier 2 · Custom YOLOv11n + CRNN",
  pretrained_onnx: "Tier 3 · Pretrained Fast-ALPR ONNX",
};

const FIGURES = [
  { file: "detection_pr_comparison.png", title: "Detection Precision-Recall Curve (Held-Out Test)" },
  { file: "ocr_tier_and_ablation.png", title: "OCR Accuracy Across 3 Tiers & Ablation Study" },
  { file: "robustness_stress_matrix.png", title: "Lighting, Glare, Tilt & Blur Robustness Stress Suite" },
  { file: "char_confusion_matrix.png", title: "Per-Character Confusion Matrix (Custom CRNN-CTC)" },
  { file: "pipeline_visual_gallery.png", title: "End-to-End Visual Pipeline Gallery (Raw → Rectified → CLAHE)" },
];

export function BenchmarksTab({ metrics }: Props) {
  const [zoomImg, setZoomImg] = useState<string | null>(null);

  if (!metrics) {
    return (
      <div className="card">
        <p style={{ color: "var(--text-muted)" }}>
          Evaluation metrics are not loaded yet. Run <code>src/evaluate.py</code> to generate <code>reports/metrics.json</code>.
        </p>
      </div>
    );
  }

  const t2Det = metrics.detection.custom_yolo_crnn;
  const t2Ocr = metrics.ocr.custom_yolo_crnn;
  const t3Ocr = metrics.ocr.pretrained_onnx;
  const t2Lat = metrics.latency.custom_yolo_crnn;

  return (
    <div>
      {/* Headline KPI Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">YOLOv11n Detection mAP@0.5</div>
          <div className="kpi-value">{t2Det ? `${(t2Det.map50 * 100).toFixed(1)}%` : "—"}</div>
          <div className="kpi-sub">mAP@0.5:0.95 {t2Det ? `${(t2Det.map50_95 * 100).toFixed(1)}%` : ""}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Custom CRNN Exact-Match</div>
          <div className="kpi-value">{t2Ocr ? `${(t2Ocr.exact_match * 100).toFixed(1)}%` : "—"}</div>
          <div className="kpi-sub">Char Acc {t2Ocr ? `${(t2Ocr.char_accuracy * 100).toFixed(1)}%` : ""} (CER {t2Ocr ? `${(t2Ocr.cer * 100).toFixed(1)}%` : ""})</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Pretrained Fast-ALPR ONNX</div>
          <div className="kpi-value">{t3Ocr ? `${(t3Ocr.exact_match * 100).toFixed(1)}%` : "—"}</div>
          <div className="kpi-sub">Char Acc {t3Ocr ? `${(t3Ocr.char_accuracy * 100).toFixed(1)}%` : ""} (CER {t3Ocr ? `${(t3Ocr.cer * 100).toFixed(1)}%` : ""})</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">End-to-End Throughput (Tier 2)</div>
          <div className="kpi-value">{t2Lat ? `${t2Lat.fps} FPS` : "—"}</div>
          <div className="kpi-sub">{t2Lat ? `${t2Lat.total_ms.toFixed(1)} ms / frame` : ""}</div>
        </div>
      </div>

      {/* Detection & OCR 3-Tier Tables */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-title">3-Tier Detection Benchmark (Held-Out Test Split)</div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Tier</th>
                <th>mAP@0.5</th>
                <th>mAP@0.5:0.95</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Mean IoU</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(metrics.detection).map(([tid, d]) => (
                <tr key={tid}>
                  <td style={{ fontWeight: 600 }}>{TIER_NAMES[tid] || tid}</td>
                  <td className="mono">{(d.map50 * 100).toFixed(2)}%</td>
                  <td className="mono">{(d.map50_95 * 100).toFixed(2)}%</td>
                  <td className="mono">{(d.precision * 100).toFixed(2)}%</td>
                  <td className="mono">{(d.recall * 100).toFixed(2)}%</td>
                  <td className="mono">{(d.f1 * 100).toFixed(2)}%</td>
                  <td className="mono">{d.mean_iou.toFixed(3)}</td>
                  <td className="mono">{d.latency_ms.toFixed(1)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-title">3-Tier OCR Benchmark (95% Bootstrap CIs)</div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Tier</th>
                <th>Samples</th>
                <th>Exact-Match</th>
                <th>95% CI</th>
                <th>CER</th>
                <th>Char Acc (1-CER)</th>
                <th>Indian Valid Rate</th>
                <th>OCR Latency</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(metrics.ocr).map(([tid, o]) => (
                <tr key={tid}>
                  <td style={{ fontWeight: 600 }}>{TIER_NAMES[tid] || tid}</td>
                  <td className="mono">{o.n_samples}</td>
                  <td className="mono">{(o.exact_match * 100).toFixed(2)}%</td>
                  <td className="mono">
                    [{(o.exact_match_ci95[0] * 100).toFixed(1)}%, {(o.exact_match_ci95[1] * 100).toFixed(1)}%]
                  </td>
                  <td className="mono">{(o.cer * 100).toFixed(2)}%</td>
                  <td className="mono">{(o.char_accuracy * 100).toFixed(2)}%</td>
                  <td className="mono">{(o.indian_valid_rate * 100).toFixed(1)}%</td>
                  <td className="mono">{o.ocr_ms.toFixed(1)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Stress Suite Table */}
      {Object.keys(metrics.stress_suite || {}).length > 0 && (
        <div className="card" style={{ marginBottom: 16 }}>
          <div className="card-title">
            Lighting, Glare, Angle & Blur Stress Suite ({TIER_NAMES[metrics.stress_tier] || metrics.stress_tier})
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Condition</th>
                  <th>Raw Exact-Match</th>
                  <th>Enhanced + Grammar Exact-Match</th>
                  <th>Raw CER</th>
                  <th>Enhanced CER</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(metrics.stress_suite).map(([cond, s]) => (
                  <tr key={cond}>
                    <td style={{ fontWeight: 600 }}>{cond.replace("_", " ").toUpperCase()}</td>
                    <td className="mono">{(s.raw_exact_match * 100).toFixed(1)}%</td>
                    <td className="mono" style={{ color: "var(--accent)", fontWeight: 700 }}>
                      {(s.enhanced_exact_match * 100).toFixed(1)}%
                    </td>
                    <td className="mono">{(s.raw_cer * 100).toFixed(1)}%</td>
                    <td className="mono">{(s.enhanced_cer * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Unseen Indian Real-World E2E Benchmark */}
      {Object.keys(metrics.unseen_indian_e2e || {}).length > 0 && (
        <div className="card" style={{ marginBottom: 16 }}>
          <div className="card-title">Strictly Unseen Real-World Indian Road E2E (DataCluster Labs)</div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Tier</th>
                  <th>Images</th>
                  <th>Plates</th>
                  <th>Det Recall@0.5</th>
                  <th>E2E Exact-Match</th>
                  <th>E2E CER</th>
                  <th>Avg Total Latency</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(metrics.unseen_indian_e2e).map(([tid, u]) => (
                  <tr key={tid}>
                    <td style={{ fontWeight: 600 }}>{TIER_NAMES[tid] || tid}</td>
                    <td className="mono">{u.n_images}</td>
                    <td className="mono">{u.n_gt_plates}</td>
                    <td className="mono">{(u.det_recall_50 * 100).toFixed(1)}%</td>
                    <td className="mono">{(u.e2e_exact_match * 100).toFixed(1)}%</td>
                    <td className="mono">{(u.e2e_cer * 100).toFixed(1)}%</td>
                    <td className="mono">{u.avg_total_ms.toFixed(1)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Generated Figures */}
      <div className="figures-grid">
        {FIGURES.map((fig) => (
          <div
            key={fig.file}
            className="figure-card"
            onClick={() => setZoomImg(`/api/figures/${fig.file}`)}
          >
            <img src={`/api/figures/${fig.file}`} alt={fig.title} loading="lazy" />
            <p>{fig.title}</p>
          </div>
        ))}
      </div>

      {zoomImg && (
        <div className="lightbox" onClick={() => setZoomImg(null)}>
          <img src={zoomImg} alt="Evaluation figure enlarged" />
        </div>
      )}
    </div>
  );
}
