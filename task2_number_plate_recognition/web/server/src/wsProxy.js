const { WebSocketServer, WebSocket } = require("ws");
const { saveSighting } = require("./routes/anpr");

function getMlWsUrl() {
  const base = (process.env.ML_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
  return base.replace(/^http/, "ws") + "/ml/ws/stream";
}

function attachWebSocketProxy(server) {
  const wss = new WebSocketServer({ noServer: true });

  server.on("upgrade", (request, socket, head) => {
    const urlPath = (request.url || "").split("?")[0];
    if (urlPath !== "/ws/stream") {
      socket.destroy();
      return;
    }
    wss.handleUpgrade(request, socket, head, (ws) => {
      wss.emit("connection", ws, request);
    });
  });

  wss.on("connection", (clientWs) => {
    const upstream = new WebSocket(getMlWsUrl());

    upstream.on("open", () => {
      clientWs.on("message", (data, isBinary) => {
        if (upstream.readyState === WebSocket.OPEN) {
          upstream.send(data, { binary: isBinary });
        }
      });
    });

    upstream.on("message", async (data, isBinary) => {
      if (clientWs.readyState === WebSocket.OPEN) {
        clientWs.send(data, { binary: isBinary });
      }
      if (!isBinary) {
        try {
          const parsed = JSON.parse(data.toString());
          for (const s of parsed.confirmed_sightings || []) {
            await saveSighting({
              plateText: s.consensus_plate,
              displayText: s.display_plate || s.consensus_plate,
              rawText: s.raw_text || "",
              formatType: s.format_type || "GENERIC",
              stateCode: s.state_code || null,
              stateName: s.state_name || null,
              confidence: s.avg_confidence || 0,
              tier: parsed.tier || "custom_yolo_crnn",
              sourceType: "webcam",
              sourceName: "live_webcam",
              lightingAction: s.lighting_action || "normal",
              skewAngleDeg: s.skew_angle_deg || 0,
              isTwoLine: Boolean(s.is_two_line),
              latencyMs: parsed.timings_ms?.total_ms || 0,
              cropPreviewB64: s.best_crop_b64 || "",
            });
          }
        } catch (_err) {
          // ignore malformed frames
        }
      }
    });

    const cleanup = () => {
      if (upstream.readyState === WebSocket.OPEN || upstream.readyState === WebSocket.CONNECTING) {
        upstream.close();
      }
      if (clientWs.readyState === WebSocket.OPEN || clientWs.readyState === WebSocket.CONNECTING) {
        clientWs.close();
      }
    };

    clientWs.on("close", cleanup);
    clientWs.on("error", cleanup);
    upstream.on("close", cleanup);
    upstream.on("error", cleanup);
  });
}

module.exports = { attachWebSocketProxy };
