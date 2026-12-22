const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const mongoose = require("mongoose");

const MONGODB_URI =
  process.env.MONGODB_URI || "mongodb://localhost:27017/atlanta_speaker_verify";

const FALLBACK_DIR = process.env.VERCEL
  ? path.join(os.tmpdir(), "atlanta_speaker_verify")
  : path.join(__dirname, "..", "data");
const FALLBACK_FILE = path.join(FALLBACK_DIR, "fallback_store.json");

let storageMode = "mongodb";
let connectPromise = null;

function ensureFallbackFile() {
  if (!fs.existsSync(FALLBACK_DIR)) {
    fs.mkdirSync(FALLBACK_DIR, { recursive: true });
  }
  if (!fs.existsSync(FALLBACK_FILE)) {
    fs.writeFileSync(
      FALLBACK_FILE,
      JSON.stringify({ speakers: [], sessions: [] }, null, 2),
      "utf-8"
    );
  }
}

function readFallback() {
  ensureFallbackFile();
  return JSON.parse(fs.readFileSync(FALLBACK_FILE, "utf-8"));
}

function writeFallback(data) {
  ensureFallbackFile();
  fs.writeFileSync(FALLBACK_FILE, JSON.stringify(data, null, 2), "utf-8");
}

function genId() {
  return crypto.randomBytes(12).toString("hex");
}

async function connectDB() {
  if (mongoose.connection.readyState === 1) {
    storageMode = "mongodb";
    return storageMode;
  }
  if (!connectPromise) {
    connectPromise = (async () => {
      try {
        await mongoose.connect(MONGODB_URI, {
          serverSelectionTimeoutMS: 8000,
        });
        storageMode = "mongodb";
        console.log(`[db] Connected to MongoDB: ${MONGODB_URI}`);
      } catch (err) {
        storageMode = "json_fallback";
        ensureFallbackFile();
        connectPromise = null; // allow retry on next request if transient cold error
        console.warn(
          `[db] MongoDB unreachable (${err.message}). Using local JSON fallback: ${FALLBACK_FILE}`
        );
      }
      return storageMode;
    })();
  }
  return connectPromise;
}

function getStorageMode() {
  return storageMode;
}

module.exports = {
  connectDB,
  getStorageMode,
  readFallback,
  writeFallback,
  genId,
  MONGODB_URI,
};
