const express = require("express");
const multer = require("multer");
const SpeakerProfile = require("../models/SpeakerProfile");
const { getStorageMode, readFallback, writeFallback, genId } = require("../db");

const router = express.Router();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 25 * 1024 * 1024 },
});

function getMlApiUrl() {
  return (process.env.ML_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
}

function serializeSpeaker(doc) {
  if (!doc) return null;
  const obj = typeof doc.toObject === "function" ? doc.toObject() : doc;
  const embeddings =
    obj.embeddings instanceof Map
      ? Object.fromEntries(obj.embeddings.entries())
      : obj.embeddings || {};
  return {
    id: String(obj._id || obj.id),
    name: obj.name,
    notes: obj.notes || "",
    modelsAvailable: obj.modelsAvailable || Object.keys(embeddings),
    waveformPeaks: obj.waveformPeaks || [],
    quality: obj.quality || {},
    createdAt: obj.createdAt,
  };
}

async function getSpeakerWithEmbeddings(id) {
  if (getStorageMode() === "mongodb") {
    const doc = await SpeakerProfile.findById(id);
    if (!doc) return null;
    const obj = doc.toObject();
    const embeddings =
      obj.embeddings instanceof Map
        ? Object.fromEntries(obj.embeddings.entries())
        : obj.embeddings || {};
    return {
      id: String(obj._id),
      name: obj.name,
      embeddings,
      modelsAvailable: obj.modelsAvailable || Object.keys(embeddings),
    };
  }
  const store = readFallback();
  const found = store.speakers.find((s) => s.id === id);
  return found || null;
}

router.get("/available", async (_req, res) => {
  try {
    const resp = await fetch(`${getMlApiUrl()}/ml/dataset-speakers`);
    if (!resp.ok) {
      return res.json({ datasetSpeakers: [] });
    }
    const data = await resp.json();
    return res.json({ datasetSpeakers: data.speakers || [] });
  } catch (_err) {
    return res.json({ datasetSpeakers: [] });
  }
});

router.get("/", async (_req, res) => {
  try {
    if (getStorageMode() === "mongodb") {
      const docs = await SpeakerProfile.find().sort({ createdAt: -1 }).limit(100);
      return res.json({
        storage: "mongodb",
        speakers: docs.map(serializeSpeaker),
      });
    }
    const store = readFallback();
    const speakers = [...store.speakers].sort(
      (a, b) => new Date(b.createdAt) - new Date(a.createdAt)
    );
    return res.json({
      storage: "json_fallback",
      speakers: speakers.map(serializeSpeaker),
    });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
});

router.post("/enroll", upload.single("audio"), async (req, res) => {
  try {
    const name = String(req.body.name || "").trim();
    const notes = String(req.body.notes || "").trim();
    const datasetSpeakerId = String(req.body.datasetSpeakerId || "").trim();
    if (!name) {
      return res.status(400).json({ error: "Speaker name is required." });
    }
    if (!req.file && !datasetSpeakerId) {
      return res.status(400).json({
        error: "Audio file (WAV/FLAC) or datasetSpeakerId is required.",
      });
    }

    let mlResp;
    if (req.file) {
      const form = new FormData();
      const blob = new Blob([req.file.buffer], {
        type: req.file.mimetype || "audio/wav",
      });
      form.append("audio", blob, req.file.originalname || "enroll.wav");

      mlResp = await fetch(`${getMlApiUrl()}/ml/enroll`, {
        method: "POST",
        body: form,
      });
    } else {
      mlResp = await fetch(`${getMlApiUrl()}/ml/enroll-dataset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ speaker_id: datasetSpeakerId }),
      });
    }
    const mlPayload = await mlResp.json();
    if (!mlResp.ok) {
      return res.status(mlResp.status).json({
        error:
          (mlPayload.detail && mlPayload.detail.message) ||
          mlPayload.detail ||
          "Enrollment failed",
        quality:
          mlPayload.detail && typeof mlPayload.detail === "object"
            ? mlPayload.detail
            : undefined,
      });
    }

    const record = {
      name,
      notes,
      embeddings: mlPayload.embeddings,
      modelsAvailable: mlPayload.models_used,
      waveformPeaks: mlPayload.waveform_peaks,
      quality: mlPayload.quality,
    };

    if (getStorageMode() === "mongodb") {
      const created = await SpeakerProfile.create(record);
      return res.status(201).json({
        storage: "mongodb",
        speaker: serializeSpeaker(created),
      });
    }

    const store = readFallback();
    const item = {
      id: genId(),
      ...record,
      createdAt: new Date().toISOString(),
    };
    store.speakers.unshift(item);
    writeFallback(store);
    return res.status(201).json({
      storage: "json_fallback",
      speaker: serializeSpeaker(item),
    });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
});

router.delete("/:id", async (req, res) => {
  try {
    const { id } = req.params;
    if (getStorageMode() === "mongodb") {
      const deleted = await SpeakerProfile.findByIdAndDelete(id);
      if (!deleted) {
        return res.status(404).json({ error: "Speaker profile not found." });
      }
      return res.json({ ok: true, id });
    }
    const store = readFallback();
    const prev = store.speakers.length;
    store.speakers = store.speakers.filter((s) => s.id !== id);
    if (store.speakers.length === prev) {
      return res.status(404).json({ error: "Speaker profile not found." });
    }
    writeFallback(store);
    return res.json({ ok: true, id });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
});

router.getSpeakerWithEmbeddings = getSpeakerWithEmbeddings;
module.exports = router;
