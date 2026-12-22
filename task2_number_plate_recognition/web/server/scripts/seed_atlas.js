/**
 * Manual MongoDB Atlas seeder for Task 2 ANPR sightings.
 * Usage:
 *   MONGODB_URI="mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/atlanta_task2_anpr?retryWrites=true&w=majority" node scripts/seed_atlas.js
 */
require("dotenv").config();
const fs = require("fs");
const path = require("path");
const mongoose = require("mongoose");
const Sighting = require("../src/models/Sighting");

async function main() {
  const uri = process.env.MONGODB_URI;
  if (!uri) {
    console.error("Set MONGODB_URI env var before running seed_atlas.js");
    process.exit(1);
  }
  const seedPath = path.join(__dirname, "..", "data", "seed_sightings.json");
  const docs = JSON.parse(fs.readFileSync(seedPath, "utf-8"));
  await mongoose.connect(uri, { serverSelectionTimeoutMS: 8000 });
  const existing = await Sighting.countDocuments();
  if (existing > 0) {
    console.log(`Collection already has ${existing} sightings; skipping duplicate insert.`);
  } else {
    const inserted = await Sighting.insertMany(docs, { ordered: false });
    console.log(`Inserted ${inserted.length} sightings into MongoDB Atlas.`);
  }
  await mongoose.disconnect();
}

main().catch((err) => {
  console.error("Seed error:", err);
  process.exit(1);
});
