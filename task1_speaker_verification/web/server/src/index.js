require("dotenv").config();
const http = require("http");
const path = require("path");
const fs = require("fs");
const express = require("express");
const cors = require("cors");
const morgan = require("morgan");

const { connectDB, getStorageMode } = require("./db");
const speakersRouter = require("./routes/speakers");
const verifyRouter = require("./routes/verify");
const { attachWebSocketProxy } = require("./wsProxy");

const PORT = Number(process.env.PORT || 5000);
function getMlApiUrl() {
  return (process.env.ML_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
}

const app = express();
app.use(cors());
app.use(express.json({ limit: "2mb" }));
app.use(morgan("dev"));

// Ensure database connection is initialized lazily in serverless runtimes
app.use(async (_req, _res, next) => {
  try {
    await connectDB();
  } catch (_err) {
    // connectDB already handles fallback mode cleanly
  }
  next();
});

app.get("/api/health", async (_req, res) => {
  let ml = { status: "offline", models: [] };
  try {
    const resp = await fetch(`${getMlApiUrl()}/ml/health`);
    if (resp.ok) {
      ml = await resp.json();
    }
  } catch (_err) {
    ml = { status: "unreachable", models: [] };
  }
  res.json({
    status: "ok",
    storage: getStorageMode(),
    mlService: ml,
  });
});

app.use("/api/speakers", speakersRouter);
app.use("/api", verifyRouter);

// Serve built React frontend in production mode
const clientDist = path.join(__dirname, "..", "..", "client", "dist");
if (fs.existsSync(clientDist)) {
  app.use(express.static(clientDist));
  app.get("*", (req, res, next) => {
    if (req.path.startsWith("/api/") || req.path.startsWith("/ws/")) {
      return next();
    }
    res.sendFile(path.join(clientDist, "index.html"));
  });
}

const server = http.createServer(app);
attachWebSocketProxy(server);

async function start() {
  await connectDB();
  server.listen(PORT, () => {
    console.log(`[server] Express gateway listening on http://localhost:${PORT}`);
    console.log(`[server] Storage mode: ${getStorageMode()} | ML API: ${getMlApiUrl()}`);
  });
}

if (require.main === module) {
  start().catch((err) => {
    console.error("[server] Fatal startup error:", err);
    process.exit(1);
  });
}

// Export http.Server so Vercel Functions (Fluid Compute) handles both HTTP and WebSocket upgrades
module.exports = server;
