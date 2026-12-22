const { WebSocketServer, WebSocket } = require("ws");
const { URL } = require("url");
const { connectDB } = require("./db");
const speakersRouter = require("./routes/speakers");
const verifyRouter = require("./routes/verify");

function getMlWsUrl() {
  return (process.env.ML_API_URL || "http://127.0.0.1:8000")
    .replace(/\/+$/, "")
    .replace(/^http:/, "ws:")
    .replace(/^https:/, "wss:");
}

function attachWebSocketProxy(server) {
  const wss = new WebSocketServer({ noServer: true });

  server.on("upgrade", (req, socket, head) => {
    const parsed = new URL(req.url, `http://${req.headers.host || "localhost"}`);
    const match = parsed.pathname.match(/^\/ws\/verify\/([^/]+)$/);
    if (!match) {
      socket.destroy();
      return;
    }
    wss.handleUpgrade(req, socket, head, (clientWs) => {
      handleClientConnection(clientWs, match[1], parsed.searchParams);
    });
  });
}

async function handleClientConnection(clientWs, speakerId, params) {
  await connectDB();
  const modelTier = params.get("model") || "custom_tdnn";
  const thresholdParam = params.get("threshold");
  const mode = params.get("mode") || "live_mic";
  const sourceLabel = params.get("source") || mode;

  let speaker;
  try {
    speaker = await speakersRouter.getSpeakerWithEmbeddings(speakerId);
  } catch (err) {
    clientWs.send(JSON.stringify({ type: "error", message: err.message }));
    clientWs.close();
    return;
  }

  if (!speaker || !speaker.embeddings[modelTier]) {
    clientWs.send(
      JSON.stringify({
        type: "error",
        message: "Enrolled speaker or selected model embedding not found.",
      })
    );
    clientWs.close();
    return;
  }

  const upstream = new WebSocket(`${getMlWsUrl()}/ml/ws/verify`);
  const verdicts = [];
  let sessionSaved = false;
  let configuredThreshold = thresholdParam ? Number(thresholdParam) : 0.65;

  const saveSummary = async () => {
    if (sessionSaved || verdicts.length === 0) return;
    sessionSaved = true;
    const speechVerdicts = verdicts.filter((v) => v.decision !== "SILENCE");
    const last = verdicts[verdicts.length - 1];
    let finalDecision = "SILENCE";
    let avgScore = 0;
    let maxScore = 0;
    let avgLatency = 0;

    if (speechVerdicts.length > 0) {
      avgScore =
        speechVerdicts.reduce((acc, v) => acc + Number(v.raw_score || 0), 0) /
        speechVerdicts.length;
      maxScore = Math.max(...speechVerdicts.map((v) => Number(v.raw_score || 0)));
      avgLatency =
        speechVerdicts.reduce((acc, v) => acc + Number(v.latency_ms || 0), 0) /
        speechVerdicts.length;
      const targetVotes = speechVerdicts.filter((v) => v.decision === "TARGET").length;
      finalDecision =
        targetVotes >= speechVerdicts.length / 2 ? "TARGET" : "NON_TARGET";
    }

    try {
      await verifyRouter.logSession({
        speakerId: speaker.id,
        speakerName: speaker.name,
        modelTier,
        mode: ["live_mic", "file_stream", "single_file"].includes(mode)
          ? mode
          : "live_mic",
        finalDecision,
        avgScore: Number(avgScore.toFixed(4)),
        maxScore: Number(maxScore.toFixed(4)),
        threshold: Number(configuredThreshold.toFixed(4)),
        avgLatencyMs: Number(avgLatency.toFixed(2)),
        chunkCount: verdicts.length,
        durationSec: Number((last?.timestamp_sec || 0).toFixed(2)),
        sourceLabel,
      });
    } catch (err) {
      console.error("[ws-proxy] Failed to persist session:", err.message);
    }
  };

  upstream.on("open", () => {
    upstream.send(
      JSON.stringify({
        target_embedding: speaker.embeddings[modelTier],
        model_tier: modelTier,
        threshold: thresholdParam ? Number(thresholdParam) : null,
        pcm_format: "float32",
      })
    );
  });

  upstream.on("message", (data, isBinary) => {
    if (!isBinary) {
      try {
        const msg = JSON.parse(data.toString());
        if (msg.type === "ready" && msg.threshold !== undefined) {
          configuredThreshold = Number(msg.threshold);
        } else if (msg.type === "verdict") {
          verdicts.push(msg);
          configuredThreshold = Number(msg.threshold || configuredThreshold);
        }
      } catch (_err) {
        // pass through raw frame
      }
    }
    if (clientWs.readyState === WebSocket.OPEN) {
      clientWs.send(data, { binary: isBinary });
    }
  });

  upstream.on("error", (err) => {
    if (clientWs.readyState === WebSocket.OPEN) {
      clientWs.send(
        JSON.stringify({ type: "error", message: `ML stream error: ${err.message}` })
      );
      clientWs.close();
    }
  });

  upstream.on("close", async () => {
    await saveSummary();
    if (clientWs.readyState === WebSocket.OPEN) {
      clientWs.close();
    }
  });

  clientWs.on("message", (data, isBinary) => {
    if (upstream.readyState === WebSocket.OPEN) {
      upstream.send(data, { binary: isBinary });
    }
  });

  clientWs.on("close", async () => {
    await saveSummary();
    if (upstream.readyState === WebSocket.OPEN) {
      upstream.close();
    }
  });
}

module.exports = { attachWebSocketProxy };
