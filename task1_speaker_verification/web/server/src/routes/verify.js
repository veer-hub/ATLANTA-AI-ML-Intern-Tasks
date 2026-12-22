const express = require("express");
const multer = require("multer");
const VerificationSession = require("../models/VerificationSession");
const speakersRouter = require("./speakers");
const { getStorageMode, readFallback, writeFallback, genId } = require("../db");

const router = express.Router();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 25 * 1024 * 1024 },
});

function getMlApiUrl() {
  return (process.env.ML_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
}

async function logSession(payload) {
  if (getStorageMode() === "mongodb") {
    return await VerificationSession.create(payload);
  }
  const store = readFallback();
  const item = {
    id: genId(),
    ...payload,
    createdAt: new Date().toISOString(),
  };
  store.sessions.unshift(item);
  store.sessions = store.sessions.slice(0, 200);
  writeFallback(store);
  return item;
}

router.post("/verify/file", upload.single("audio"), async (req, res) => {
  try {
    const speakerId = String(req.body.speakerId || "").trim();
    const modelTier = String(req.body.modelTier || "custom_tdnn").trim();
    const thresholdRaw = req.body.threshold;
    if (!speakerId) {
      return res.status(400).json({ error: "speakerId is required." });
    }
    if (!req.file) {
      return res.status(400).json({ error: "Audio file is required." });
    }

    const speaker = await speakersRouter.getSpeakerWithEmbeddings(speakerId);
    if (!speaker) {
      return res.status(404).json({ error: "Enrolled speaker not found." });
    }
    const targetEmb = speaker.embeddings[modelTier];
    if (!targetEmb) {
      return res.status(400).json({
        error: `Speaker '${speaker.name}' does not have an embedding for model '${modelTier}'. Re-enroll speaker.`,
      });
    }

    const form = new FormData();
    const blob = new Blob([req.file.buffer], {
      type: req.file.mimetype || "audio/wav",
    });
    form.append("audio", blob, req.file.originalname || "probe.wav");
    form.append("target_embedding", JSON.stringify(targetEmb));
    form.append("model_tier", modelTier);
    if (thresholdRaw !== undefined && thresholdRaw !== "") {
      form.append("threshold", String(thresholdRaw));
    }

    const mlResp = await fetch(`${getMlApiUrl()}/ml/verify`, {
      method: "POST",
      body: form,
    });
    const mlPayload = await mlResp.json();
    if (!mlResp.ok) {
      return res.status(mlResp.status).json({
        error: mlPayload.detail || "Verification failed",
      });
    }

    const speechChunks = (mlPayload.chunks || []).filter((c) => c.decision !== "SILENCE");
    const maxScore =
      speechChunks.length > 0
        ? Math.max(...speechChunks.map((c) => c.raw_score))
        : mlPayload.utterance_score;

    const sessionRecord = await logSession({
      speakerId: speaker.id,
      speakerName: speaker.name,
      modelTier,
      mode: "single_file",
      finalDecision: mlPayload.decision,
      avgScore: Number(mlPayload.aggregate_score.toFixed(4)),
      maxScore: Number(maxScore.toFixed(4)),
      threshold: mlPayload.threshold,
      avgLatencyMs: mlPayload.avg_latency_ms,
      chunkCount: (mlPayload.chunks || []).length,
      durationSec: mlPayload.metadata?.duration_sec || 0,
      sourceLabel: req.file.originalname || "uploaded_audio",
    });

    return res.json({
      speaker: { id: speaker.id, name: speaker.name },
      result: mlPayload,
      sessionId: String(sessionRecord._id || sessionRecord.id),
    });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
});

router.get("/sessions", async (_req, res) => {
  try {
    if (getStorageMode() === "mongodb") {
      const docs = await VerificationSession.find().sort({ createdAt: -1 }).limit(100);
      return res.json({
        storage: "mongodb",
        sessions: docs.map((d) => ({
          id: String(d._id),
          speakerId: d.speakerId,
          speakerName: d.speakerName,
          modelTier: d.modelTier,
          mode: d.mode,
          finalDecision: d.finalDecision,
          avgScore: d.avgScore,
          maxScore: d.maxScore,
          threshold: d.threshold,
          avgLatencyMs: d.avgLatencyMs,
          chunkCount: d.chunkCount,
          durationSec: d.durationSec,
          sourceLabel: d.sourceLabel,
          createdAt: d.createdAt,
        })),
      });
    }
    const store = readFallback();
    return res.json({
      storage: "json_fallback",
      sessions: store.sessions,
    });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
});

router.get("/benchmarks", async (_req, res) => {
  try {
    const resp = await fetch(`${getMlApiUrl()}/ml/metrics`);
    if (!resp.ok) {
      return res.status(resp.status).json({ error: "Benchmarks not available yet." });
    }
    const data = await resp.json();
    return res.json(data);
  } catch (err) {
    return res.status(502).json({ error: `ML service unreachable: ${err.message}` });
  }
});

router.get("/figures/:name", async (req, res) => {
  try {
    const safeName = String(req.params.name).replace(/[^a-zA-Z0-9._-]/g, "");
    const resp = await fetch(`${getMlApiUrl()}/ml/figures/${safeName}`);
    if (!resp.ok) {
      return res.status(resp.status).end();
    }
    res.setHeader("Content-Type", resp.headers.get("content-type") || "image/png");
    const arr = await resp.arrayBuffer();
    return res.send(Buffer.from(arr));
  } catch (err) {
    return res.status(502).json({ error: err.message });
  }
});

router.logSession = logSession;
module.exports = router;
