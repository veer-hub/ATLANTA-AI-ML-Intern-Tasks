import { useState } from "react";
import { RefreshCw, Trash2 } from "lucide-react";
import { AuditSighting } from "../types";
import { PlateBadge } from "./PlateBadge";

interface Props {
  items: AuditSighting[];
  storageMode: string;
  onRefresh: (filters: { q: string; formatType: string; state: string; tier: string }) => void;
  onDelete: (id: string) => void;
}

export function AuditLogTab({ items, storageMode, onRefresh, onDelete }: Props) {
  const [q, setQ] = useState("");
  const [formatType, setFormatType] = useState("");
  const [state, setState] = useState("");
  const [tier, setTier] = useState("");

  const applyFilters = (next?: Partial<{ q: string; formatType: string; state: string; tier: string }>) => {
    const f = {
      q: next?.q ?? q,
      formatType: next?.formatType ?? formatType,
      state: next?.state ?? state,
      tier: next?.tier ?? tier,
    };
    onRefresh(f);
  };

  const uniqueStates = Array.from(new Set(items.map((i) => i.stateCode).filter(Boolean) as string[])).sort();

  return (
    <div className="card">
      <div className="card-title">
        <span>Persisted Sightings Audit Log</span>
        <span className={`meta-pill ${storageMode === "mongodb" ? "ok" : "warn"}`}>
          Storage: {storageMode === "mongodb" ? "MongoDB" : "JSON Fallback"}
        </span>
      </div>

      <div className="filter-bar">
        <input
          className="input"
          placeholder="Search plate (e.g. MH12)..."
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            applyFilters({ q: e.target.value });
          }}
        />
        <select
          className="select"
          value={formatType}
          onChange={(e) => {
            setFormatType(e.target.value);
            applyFilters({ formatType: e.target.value });
          }}
        >
          <option value="">All Formats</option>
          <option value="INDIAN_HSRP">Indian HSRP</option>
          <option value="INDIAN_BH">BH Series</option>
          <option value="GENERIC">Generic</option>
        </select>
        <select
          className="select"
          value={state}
          onChange={(e) => {
            setState(e.target.value);
            applyFilters({ state: e.target.value });
          }}
        >
          <option value="">All States</option>
          {uniqueStates.map((st) => (
            <option key={st} value={st}>{st}</option>
          ))}
        </select>
        <select
          className="select"
          value={tier}
          onChange={(e) => {
            setTier(e.target.value);
            applyFilters({ tier: e.target.value });
          }}
        >
          <option value="">All Tiers</option>
          <option value="custom_yolo_crnn">Custom YOLOv11n + CRNN</option>
          <option value="pretrained_onnx">Pretrained Fast-ALPR</option>
          <option value="classical_cv">Classical OpenCV</option>
        </select>
        <button className="btn btn-ghost" onClick={() => applyFilters()}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Crop</th>
              <th>Plate</th>
              <th>State</th>
              <th>Source</th>
              <th>Tier</th>
              <th>Lighting</th>
              <th>Conf</th>
              <th>Timestamp</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {items.length === 0 ? (
              <tr>
                <td colSpan={9} style={{ textAlign: "center", padding: 28, color: "var(--text-muted)" }}>
                  No sightings logged yet. Run an image, video, or webcam capture from the Workbench tab.
                </td>
              </tr>
            ) : (
              items.map((item) => (
                <tr key={item._id}>
                  <td>
                    {item.cropPreviewB64 && (
                      <img
                        className="crop-thumb"
                        src={`data:image/jpeg;base64,${item.cropPreviewB64}`}
                        alt={item.displayText}
                      />
                    )}
                  </td>
                  <td>
                    <PlateBadge displayText={item.displayText} formatType={item.formatType} small />
                  </td>
                  <td>{item.stateCode || "—"}</td>
                  <td>{item.sourceType}</td>
                  <td className="mono">{item.tier}</td>
                  <td>{item.lightingAction}</td>
                  <td className="mono">{(item.confidence * 100).toFixed(1)}%</td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {new Date(item.createdAt).toLocaleString("en-IN", {
                      month: "short",
                      day: "2-digit",
                      hour: "2-digit",
                      minute: "2-digit",
                    })}
                  </td>
                  <td>
                    <button
                      className="btn btn-danger"
                      title="Delete sighting"
                      onClick={() => onDelete(item._id)}
                    >
                      <Trash2 size={13} />
                    </button>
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
