const mongoose = require("mongoose");

const SightingSchema = new mongoose.Schema(
  {
    plateText: { type: String, required: true, index: true },
    displayText: { type: String, required: true },
    rawText: { type: String, default: "" },
    formatType: {
      type: String,
      enum: ["INDIAN_HSRP", "INDIAN_BH", "GENERIC"],
      default: "GENERIC",
      index: true,
    },
    stateCode: { type: String, default: null, index: true },
    stateName: { type: String, default: null },
    confidence: { type: Number, default: 0 },
    tier: { type: String, default: "custom_yolo_crnn", index: true },
    sourceType: { type: String, enum: ["image", "video", "webcam"], default: "image" },
    sourceName: { type: String, default: "upload" },
    lightingAction: { type: String, default: "normal" },
    skewAngleDeg: { type: Number, default: 0 },
    isTwoLine: { type: Boolean, default: false },
    latencyMs: { type: Number, default: 0 },
    cropPreviewB64: { type: String, default: "" },
  },
  { timestamps: true }
);

module.exports = mongoose.model("PlateSighting", SightingSchema);
