const express = require("express");
const multer = require("multer");
const crypto = require("crypto");

const Sighting = require("../models/Sighting");
const { getStorageMode, readFallback, writeFallback } = require("../db");

const router = express.Router();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 80 * 1024 * 1024 } });

function getMlApiUrl() {
  return (process.env.ML_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
}

async function saveSighting(record) {
  if (!record.plateText) return null;
  if (getStorageMode() === "mongodb") {
    return Sighting.create(record);
  }
  const store = readFallback();
  const doc = {
    _id: crypto.randomUUID(),
    ...record,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
  };
  store.sightings.unshift(doc);
  if (store.sightings.length > 500) {
    store.sightings = store.sightings.slice(0, 500);
  }
  writeFallback(store);
  return doc;
}

async function proxyStream(req, res, upstreamPath) {
  try {
    const resp = await fetch(`${getMlApiUrl()}${upstreamPath}`);
    if (!resp.ok) {
      return res.status(resp.status).json({ detail: `Upstream ${upstreamPath} failed` });
    }
    const ct = resp.headers.get("content-type");
    if (ct) res.setHeader("Content-Type", ct);
    const ab = await resp.arrayBuffer();
    res.send(Buffer.from(ab));
  } catch (err) {
    res.status(502).json({ detail: err.message });
  }
}

router.get("/samples", async (_req, res) => {
  try {
    const resp = await fetch(`${getMlApiUrl()}/ml/samples`);
    const data = await resp.json();
    const mapped = (data.samples || []).map((s) => ({
      ...s,
      url: s.url.replace(/^\/ml\//, "/api/"),
    }));
    res.json({ ...data, samples: mapped });
  } catch (err) {
    res.status(502).json({ detail: err.message });
  }
});

router.get("/metrics", async (_req, res) => {
  try {
    const resp = await fetch(`${getMlApiUrl()}/ml/metrics`);
    if (!resp.ok) return res.status(resp.status).json({ detail: "metrics unavailable" });
    const data = await resp.json();
    res.json(data);
  } catch (err) {
    res.status(502).json({ detail: err.message });
  }
});

router.get("/figures/:file", (req, res) => proxyStream(req, res, `/ml/figures/${req.params.file}`));
router.get("/samples/:file", (req, res) => proxyStream(req, res, `/ml/samples/${req.params.file}`));
router.get("/outputs/:file", (req, res) => proxyStream(req, res, `/ml/outputs/${req.params.file}`));

router.post("/detect/image", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ detail: "No image uploaded" });
    }
    const form = new FormData();
    form.append("image", new Blob([req.file.buffer], { type: req.file.mimetype || "image/jpeg" }), req.file.originalname || "frame.jpg");
    form.append("tier", req.body.tier || "custom_yolo_crnn");
    form.append("enable_rectify", String(req.body.enable_rectify ?? "true"));
    form.append("enable_lighting", String(req.body.enable_lighting ?? "true"));
    form.append("enable_grammar", String(req.body.enable_grammar ?? "true"));
    form.append("conf_thresh", String(req.body.conf_thresh ?? "0.25"));

    const resp = await fetch(`${getMlApiUrl()}/ml/detect-image`, { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) return res.status(resp.status).json(data);

    // Persist detected plates to audit log
    for (const p of data.plates || []) {
      if (p.final_text) {
        await saveSighting({
          plateText: p.final_text,
          displayText: p.display_text || p.final_text,
          rawText: p.raw_text || "",
          formatType: p.format_type || "GENERIC",
          stateCode: p.state_code || null,
          stateName: p.state_name || null,
          confidence: p.combined_confidence || 0,
          tier: data.tier || "custom_yolo_crnn",
          sourceType: "image",
          sourceName: req.file.originalname || "upload.jpg",
          lightingAction: p.lighting_action || "normal",
          skewAngleDeg: p.skew_angle_deg || 0,
          isTwoLine: Boolean(p.is_two_line),
          latencyMs: data.timings_ms?.total_ms || 0,
          cropPreviewB64: p.raw_crop_b64 || "",
        });
      }
    }

    res.json(data);
  } catch (err) {
    res.status(502).json({ detail: err.message });
  }
});

router.post("/detect/video", upload.single("video"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ detail: "No video uploaded" });
    }
    const form = new FormData();
    form.append("video", new Blob([req.file.buffer], { type: req.file.mimetype || "video/mp4" }), req.file.originalname || "clip.mp4");
    form.append("tier", req.body.tier || "custom_yolo_crnn");
    form.append("enable_rectify", String(req.body.enable_rectify ?? "true"));
    form.append("enable_lighting", String(req.body.enable_lighting ?? "true"));
    form.append("enable_grammar", String(req.body.enable_grammar ?? "true"));
    form.append("conf_thresh", String(req.body.conf_thresh ?? "0.25"));

    const resp = await fetch(`${getMlApiUrl()}/ml/process-video`, { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) return res.status(resp.status).json(data);

    if (data.annotated_video_url) {
      data.annotated_video_url = data.annotated_video_url.replace(/^\/ml\//, "/api/");
    }

    for (const s of data.sightings || []) {
      await saveSighting({
        plateText: s.consensus_plate,
        displayText: s.display_plate || s.consensus_plate,
        rawText: s.raw_text || "",
        formatType: s.format_type || "GENERIC",
        stateCode: s.state_code || null,
        stateName: s.state_name || null,
        confidence: s.avg_confidence || 0,
        tier: data.tier || "custom_yolo_crnn",
        sourceType: "video",
        sourceName: req.file.originalname || "clip.mp4",
        lightingAction: s.lighting_action || "normal",
        skewAngleDeg: s.skew_angle_deg || 0,
        isTwoLine: Boolean(s.is_two_line),
        latencyMs: data.avg_frame_ms || 0,
        cropPreviewB64: s.best_crop_b64 || "",
      });
    }

    res.json(data);
  } catch (err) {
    res.status(502).json({ detail: err.message });
  }
});

router.get("/sightings", async (req, res) => {
  try {
    const q = String(req.query.q || "").trim().toUpperCase();
    const state = String(req.query.state || "").trim().toUpperCase();
    const formatType = String(req.query.formatType || "").trim().toUpperCase();
    const tier = String(req.query.tier || "").trim();
    const limit = Math.min(200, Math.max(1, Number(req.query.limit || 100)));

    if (getStorageMode() === "mongodb") {
      const filter = {};
      if (q) filter.plateText = { $regex: q.replace(/[^A-Z0-9]/g, ""), $options: "i" };
      if (state) filter.stateCode = state;
      if (formatType) filter.formatType = formatType;
      if (tier) filter.tier = tier;
      const items = await Sighting.find(filter).sort({ createdAt: -1 }).limit(limit).lean();
      return res.json({ storage: "mongodb", items });
    }

    const store = readFallback();
    let items = store.sightings || [];
    if (q) items = items.filter((i) => (i.plateText || "").toUpperCase().includes(q));
    if (state) items = items.filter((i) => (i.stateCode || "").toUpperCase() === state);
    if (formatType) items = items.filter((i) => (i.formatType || "").toUpperCase() === formatType);
    if (tier) items = items.filter((i) => i.tier === tier);
    res.json({ storage: "json_fallback", items: items.slice(0, limit) });
  } catch (err) {
    res.status(500).json({ detail: err.message });
  }
});

router.delete("/sightings/:id", async (req, res) => {
  try {
    const { id } = req.params;
    if (getStorageMode() === "mongodb") {
      await Sighting.findByIdAndDelete(id);
      return res.json({ deleted: true });
    }
    const store = readFallback();
    store.sightings = (store.sightings || []).filter((i) => String(i._id) !== String(id));
    writeFallback(store);
    res.json({ deleted: true });
  } catch (err) {
    res.status(500).json({ detail: err.message });
  }
});

module.exports = { router, saveSighting };
