const mongoose = require("mongoose");

const VerificationSessionSchema = new mongoose.Schema(
  {
    speakerId: { type: String, required: true, index: true },
    speakerName: { type: String, required: true },
    modelTier: { type: String, required: true },
    mode: {
      type: String,
      enum: ["live_mic", "file_stream", "single_file"],
      default: "single_file",
    },
    finalDecision: {
      type: String,
      enum: ["TARGET", "NON_TARGET", "SILENCE"],
      required: true,
    },
    avgScore: { type: Number, default: 0 },
    maxScore: { type: Number, default: 0 },
    threshold: { type: Number, default: 0.65 },
    avgLatencyMs: { type: Number, default: 0 },
    chunkCount: { type: Number, default: 0 },
    durationSec: { type: Number, default: 0 },
    sourceLabel: { type: String, default: "" },
  },
  { timestamps: true }
);

module.exports = mongoose.model("VerificationSession", VerificationSessionSchema);
