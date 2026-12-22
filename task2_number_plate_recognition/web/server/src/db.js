const fs = require("fs");
const path = require("path");
const os = require("os");
const crypto = require("crypto");
const mongoose = require("mongoose");
const Sighting = require("./models/Sighting");

let storageMode = "disconnected";
let connectingPromise = null;
let seeded = false;

function getFallbackPath() {
  if (process.env.VERCEL) {
    return path.join(os.tmpdir(), "atlanta_task2_sightings.json");
  }
  return path.join(__dirname, "..", "data", "fallback_store.json");
}

function loadSeedDocs() {
  const seedPath = path.join(__dirname, "..", "data", "seed_sightings.json");
  if (!fs.existsSync(seedPath)) return [];
  try {
    const raw = JSON.parse(fs.readFileSync(seedPath, "utf-8"));
    return Array.isArray(raw) ? raw : [];
  } catch (_err) {
    return [];
  }
}

async function seedIfEmpty() {
  if (seeded) return;
  const docs = loadSeedDocs();
  if (docs.length === 0) {
    seeded = true;
    return;
  }

  try {
    if (storageMode === "mongodb") {
      // Clean up any exact duplicates created by concurrent serverless cold starts
      const groups = await Sighting.aggregate([
        {
          $group: {
            _id: {
              plateText: "$plateText",
              createdAt: "$createdAt",
              sourceName: "$sourceName",
              tier: "$tier",
            },
            keep: { $first: "$_id" },
            ids: { $push: "$_id" },
            count: { $sum: 1 },
          },
        },
        { $match: { count: { $gt: 1 } } },
      ]);
      const dupIds = [];
      for (const g of groups) {
        for (const id of g.ids) {
          if (String(id) !== String(g.keep)) dupIds.push(id);
        }
      }
      if (dupIds.length > 0) {
        await Sighting.deleteMany({ _id: { $in: dupIds } });
        console.log(`[db] Deduplicated ${dupIds.length} duplicate seeded sightings.`);
      }

      const count = await Sighting.countDocuments();
      if (count === 0) {
        // Deterministic ObjectIds guarantee idempotency across concurrent cold starts
        const ops = docs.map((d, i) => {
          const detId = new mongoose.Types.ObjectId(String(i + 1).padStart(24, "6"));
          const doc = {
            ...d,
            createdAt: d.createdAt ? new Date(d.createdAt) : new Date(),
            updatedAt: d.updatedAt ? new Date(d.updatedAt) : new Date(),
          };
          return {
            updateOne: {
              filter: { _id: detId },
              update: { $setOnInsert: doc },
              upsert: true,
            },
          };
        });
        await Sighting.bulkWrite(ops, { ordered: false });
        console.log(`[db] Auto-seeded ${docs.length} till-date sightings into MongoDB (idempotent).`);
      }
      seeded = true;
      return;
    }

    const fp = getFallbackPath();
    fs.mkdirSync(path.dirname(fp), { recursive: true });
    let current = { sightings: [] };
    if (fs.existsSync(fp)) {
      try {
        current = JSON.parse(fs.readFileSync(fp, "utf-8"));
      } catch (_e) {
        current = { sightings: [] };
      }
    }
    if (!Array.isArray(current.sightings) || current.sightings.length === 0) {
      // Store newest-first to match API sort order
      const seededItems = [...docs]
        .sort((a, b) => new Date(b.createdAt || 0) - new Date(a.createdAt || 0))
        .map((d) => ({
          _id: crypto.randomBytes(12).toString("hex"),
          ...d,
        }));
      fs.writeFileSync(fp, JSON.stringify({ sightings: seededItems }, null, 2), "utf-8");
      console.log(`[db] Auto-seeded ${seededItems.length} till-date sightings into fallback store.`);
    }
    seeded = true;
  } catch (err) {
    console.warn(`[db] Seed warning: ${err.message}`);
  }
}

async function connectDB() {
  if (mongoose.connection.readyState === 1) {
    storageMode = "mongodb";
    await seedIfEmpty();
    return storageMode;
  }
  if (connectingPromise) return connectingPromise;

  const uri = process.env.MONGODB_URI || "mongodb://127.0.0.1:27017/atlanta_task2_anpr";
  connectingPromise = (async () => {
    try {
      await mongoose.connect(uri, { serverSelectionTimeoutMS: 8000 });
      storageMode = "mongodb";
      seeded = false;
      console.log("[db] Connected to MongoDB.");
      await seedIfEmpty();
      return storageMode;
    } catch (err) {
      storageMode = "json_fallback";
      console.warn(`[db] MongoDB unreachable (${err.message}). Using JSON fallback.`);
      await seedIfEmpty();
      return storageMode;
    } finally {
      // Always allow retry on subsequent cold requests if MONGODB_URI is configured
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

module.exports = { connectDB, getStorageMode, readFallback, writeFallback, seedIfEmpty };
