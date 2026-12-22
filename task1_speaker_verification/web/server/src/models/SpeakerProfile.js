const mongoose = require("mongoose");

const SpeakerProfileSchema = new mongoose.Schema(
  {
    name: { type: String, required: true, trim: true, maxlength: 80 },
    notes: { type: String, default: "", maxlength: 240 },
    embeddings: {
      type: Map,
      of: [Number],
      required: true,
    },
    modelsAvailable: { type: [String], default: [] },
    waveformPeaks: { type: [Number], default: [] },
    quality: {
      status: { type: String, default: "AUDIO_OK" },
      total_sec: { type: Number, default: 0 },
      voiced_sec: { type: Number, default: 0 },
      speech_ratio: { type: Number, default: 0 },
      rms_db: { type: Number, default: -25 },
      snr_proxy_db: { type: Number, default: 0 },
      peak_abs: { type: Number, default: 0 },
      message: { type: String, default: "" },
    },
  },
  { timestamps: true }
);

module.exports = mongoose.model("SpeakerProfile", SpeakerProfileSchema);
