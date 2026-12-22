const fs = require("fs");
const path = require("path");
const os = require("os");
const mongoose = require("mongoose");

let storageMode = "disconnected";
let connectingPromise = null;

function getFallbackPath() {
  if (process.env.VERCEL) {
    return path.join(os.tmpdir(), "atlanta_task2_sightings.json");
  }
  return path.join(__dirname, "..", "data", "fallback_store.json");
}

async function connectDB() {
  if (storageMode === "mongodb" && mongoose.connection.readyState === 1) {
    return storageMode;
  }
  if (storageMode === "json_fallback") {
    return storageMode;
  }
  if (connectingPromise) return connectingPromise;

  const uri = process.env.MONGODB_URI || "mongodb://127.0.0.1:27017/atlanta_task2_anpr";
  connectingPromise = (async () => {
    try {
      await mongoose.connect(uri, { serverSelectionTimeoutMS: 2200 });
      storageMode = "mongodb";
      return storageMode;
    } catch (_err) {
      storageMode = "json_fallback";
      const fp = getFallbackPath();
      fs.mkdirSync(path.dirname(fp), { recursive: true });
      if (!fs.existsSync(fp)) {
        fs.writeFileSync(fp, JSON.stringify({ sightings: [] }, null, 2));
      }
      return storageMode;
    } finally {
      connectingPromise = null;
    }
  })();

  return connectingPromise;
}

function getStorageMode() {
  return storageMode;
}

function readFallback() {
  const fp = getFallbackPath();
  if (!fs.existsSync(fp)) return { sightings: [] };
  try {
    return JSON.parse(fs.readFileSync(fp, "utf-8"));
  } catch (_err) {
    return { sightings: [] };
  }
}

function writeFallback(data) {
  const fp = getFallbackPath();
  fs.mkdirSync(path.dirname(fp), { recursive: true });
  fs.writeFileSync(fp, JSON.stringify(data, null, 2));
}

module.exports = { connectDB, getStorageMode, readFallback, writeFallback };
