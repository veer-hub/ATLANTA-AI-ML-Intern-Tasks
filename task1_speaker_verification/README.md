# Task 1 — Real-Time Speaker Verification System

Open-set real-time speaker verification system built for the **ATLANTA (Innovative IOT Solutions) — AI & ML Intern Final Practical Task**.

Given a short reference audio recording of any target speaker, the system extracts acoustic features, checks enrollment quality, and classifies real-time incoming audio (live microphone stream or simulated real-time file stream) as **`TARGET`**, **`NON_TARGET`**, or **`SILENCE`** — with zero retraining needed to enroll new speakers.

## Demo Walkthrough Video

- **Full Narrated Walkthrough (`03:47`, `1280×720`):** [`docs/Task1_Speaker_Verification_Walkthrough.mp4`](./docs/Task1_Speaker_Verification_Walkthrough.mp4)
- **Narration Script:** [`docs/walkthrough_script.md`](./docs/walkthrough_script.md)
- **Included Trained Checkpoints:** `checkpoints/mfcc_tdnn.pt` (~8.6 MB), `checkpoints/classical_baseline.joblib`, and `checkpoints/thresholds.json` are tracked so reviewers can run the console and CLI immediately without retraining. (`checkpoints/pretrained/voxceleb_ECAPA512.onnx` auto-downloads on first run.)

---

## Architecture

```text
Offline ML Pipeline (RTX 3060 GPU)
  LibriSpeech train-clean-100 (202 train / 22 val speakers, speaker-disjoint)
  LibriSpeech test-clean (40 strictly unseen speakers, 2,000 balanced trials)
       │
       ▼  16 kHz mono • DC removal • pre-emphasis (0.97) • -25 dBFS RMS norm
       │  Energy + spectral-flatness + ZCR VAD • voiced-only CMVN
       ├── Tier 1: 40 MFCC+Δ+ΔΔ utterance stats (480-dim) + pairwise LogReg
       ├── Tier 2: Custom PyTorch MFCC-TDNN (SE-TDNN + Attentive Stats Pooling + AAM-Softmax)
       └── Tier 3: Pretrained WeSpeaker ECAPA-c512 ONNX (80-bin Kaldi Fbank + CMN)

Live Real-Time Stack
  Browser Mic / File Stream (WebAudio 16 kHz PCM)
       │  REST + WebSocket (/api/*, /ws/verify/:speakerId)
       ▼
  Express + MongoDB Gateway (:5000)   [SpeakerProfile & VerificationSession collections]
       │  HTTP + WS Proxy
       ▼
  FastAPI ML Microservice (:8000)     [Shared RealtimeVerificationSession: 2.0s window / 0.5s hop / EMA]
       ▲
  Standalone CLI (scripts/verify_realtime.py — live mic via sounddevice or paced file stream)
```

---

## Dataset & Zero-Leakage Splits

Source: **LibriSpeech ASR Corpus** (OpenSLR #12, reproduced via `scripts/download_data.py`).

| Split | Source Subset | Speakers | Clips / Trials | Purpose |
|---|---|---:|---:|---|
| Train | `train-clean-100` (disjoint subset) | `202` | `9,036` clips (up to 45/spk) | Model training (with noise/gain + SpecAugment) |
| Validation | `train-clean-100` (held-out) | `22` | `1,000` balanced trials | Early stopping & threshold calibration |
| Test | `test-clean` (strictly unseen) | `40` | `2,000` balanced trials (`1,000` pos / `1,000` neg) | Final unbiased evaluation |

`scripts/download_data.py` and `tests/test_models_and_realtime.py` hard-assert **zero speaker ID overlap** across Train, Validation, and Test. *(Note: 224 of 251 official `train-clean-100` speaker folders were extracted locally and partitioned deterministically into 202 train / 22 val speakers.)*

---

## Evaluation Results (Unseen `test-clean`, `n = 2,000` trials)

Thresholds were calibrated strictly on `val_trials.csv` (never tuned on the test set). Latency measured per `2.0 s` real-time window.

| Model Tier | Val Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | EER | CPU Latency | GPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tier 1: Classical MFCC (Baseline)** | `0.325` | `68.70%` | `0.6735` | `0.7260` | `0.6987` | `0.7449` | `30.80%` | `8.7 ms` | — |
| **Tier 2: Custom MFCC-TDNN (Trained)** | `0.684` | **`87.40%`** | **`0.9895`** | `0.7560` | **`0.8571`** | **`0.9697`** | **`8.80%`** | `11.3 ms` | **`6.8 ms`** |
| **Tier 3: Pretrained WeSpeaker ECAPA-c512 (ONNX)** | `0.721` | **`99.15%`** | **`0.9960`** | **`0.9870`** | **`0.9915`** | **`0.9991`** | **`0.75%`** | `20.9 ms` | — |

### Key Observations
- **Custom MFCC-TDNN (from scratch):** Training our compact SE-TDNN + Attentive Statistics Pooling network with **AAM-Softmax** (`margin=0.2, scale=30.0`) on 202 speakers reduced EER by **3.5×** on completely unseen speakers (`30.80% → 8.80%`) and achieved **`0.9697` ROC-AUC** with **`6.8 ms` GPU / `11.3 ms` CPU** latency (`RTF = 0.0057`).
- **Threshold calibration shift:** On the held-out `train-clean-100` validation set (`val_EER = 1.80%`, `val_F1 = 0.9830`), the optimal threshold was `0.684`. Applied unchanged to unseen `test-clean` speakers, it yields very high precision (**`98.95%`**, only `8` false accepts out of `1,000` impostor trials) with more conservative recall (`75.6%`). The live web UI exposes a threshold slider so operators can trade FAR vs. FRR in real time.
- **Pretrained upper bound:** WeSpeaker `ECAPA-c512` ONNX (trained on VoxCeleb's 7,205 speakers) runs through the exact same VAD and real-time engine as an optional benchmark tier (`99.15%` Accuracy, `0.75%` EER).

### Generated Figures (`reports/figures/`)
- ![ROC Comparison](reports/figures/roc_comparison.png)
- ![Score Distributions](reports/figures/score_distributions.png)
- ![Confusion Matrices](reports/figures/confusion_matrices.png)
- ![MFCC Feature Inspection](reports/figures/mfcc_feature_inspection.png)

---

## Real-Time Design Details

Informed by production systems (**Picovoice Eagle**, **SpeechBrain ECAPA-TDNN**, **Resemblyzer**, **WeSpeaker**):
- **Enrollment quality gate:** Rejects clips that are too short (`TOO_SHORT`), silent/noisy (`LOW_SPEECH`), or heavily clipped (`CLIPPING`) before storing embeddings.
- **VAD-before-CMVN:** Lightweight frame-level energy + spectral-flatness + ZCR VAD with hangover smoothing prevents silence from corrupting utterance cepstral normalization and avoids flaky C++ compiler wheels on Windows.
- **Sliding-window streaming:** `2.0 s` ring buffer updated every `0.5 s` with exponential moving average (`alpha=0.45`) smoothing and `±0.02` hysteresis around the decision threshold to eliminate flickering.
- **No `ffmpeg` required:** Python loads WAV/FLAC via `soundfile`; the React console encodes mic recordings directly to 16 kHz mono WAV and streams 16 kHz Float32 PCM frames over WebSocket.

---

## Project Structure

```text
task1_speaker_verification/
├── configs/default.yaml          # Audio, VAD, MFCC, model & real-time config
├── scripts/
│   ├── download_data.py          # LibriSpeech download & speaker-disjoint manifests
│   └── verify_realtime.py        # Standalone CLI (live mic or paced file stream)
├── src/
│   ├── audio/                    # preprocess.py, features.py, augment.py
│   ├── models/                   # base.py, baseline.py, tdnn.py, pretrained_onnx.py, registry.py
│   ├── realtime/engine.py        # Ring-buffer + VAD + EMA + hysteresis engine
│   ├── train.py                  # Trains Tier 1 & Tier 2 (AMP GPU) + calibrates thresholds
│   └── evaluate.py               # Unseen test evaluation + metrics.json + 4 PNG figures
├── ml_service/                   # FastAPI REST + WebSocket microservice (:8000)
├── web/
│   ├── server/                   # Express + Mongoose (MongoDB w/ JSON fallback) + WS proxy (:5000)
│   └── client/                   # React + Vite + TypeScript utilitarian audio console (:5173)
├── tests/                        # pytest suite (DSP, manifests, models, realtime, FastAPI)
├── reports/                      # metrics.json, training_history.json, figures/*.png
├── run_dev.ps1                   # One-command launcher for FastAPI + Express + Vite
└── README.md
```

---

## How to Run

### 1. Environment & Data Preparation
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
# Install local dev/training/CLI deps (use requirements.txt for lean CPU serving)
.\.venv\Scripts\pip.exe install -r requirements-dev.txt

# Download LibriSpeech & generate speaker-disjoint manifests (or add --prepare-only)
.\.venv\Scripts\python.exe scripts\download_data.py
```

### 2. Train & Evaluate
```powershell
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\evaluate.py
```
*(Optional ONNX export of custom `MFCCSpeakerTDNN` skips gracefully if `onnxscript` is not installed; PyTorch `.pt` inference runs natively on GPU/CPU in 6.8–11.3 ms.)*

### 3. Standalone Real-Time CLI
```powershell
# Simulated real-time file streaming
.\.venv\Scripts\python.exe scripts\verify_realtime.py `
  --enroll path\to\reference.flac `
  --source path\to\incoming.flac `
  --model custom_tdnn --realtime

# Live microphone verification (record 6s reference, then stream live mic)
.\.venv\Scripts\python.exe scripts\verify_realtime.py --enroll-mic --duration 6 --source mic --model custom_tdnn
```

### 4. Full-Stack MERN + FastAPI Console
```powershell
# Install JS deps once
cd web\server; npm install; cd ..\client; npm install; cd ..\..

# Launch FastAPI (:8000), Express+MongoDB (:5000), and React+Vite (:5173)
.\run_dev.ps1
```
- **Console UI:** http://localhost:5173 (`Workbench`, `Benchmarks`, `Audit Log`)
- **Express API:** http://localhost:5000/api/health
- **FastAPI Docs:** http://localhost:8000/docs

*(If local MongoDB is unreachable, Express automatically falls back to `web/server/data/fallback_store.json`.)*

### 5. API Endpoints
| Service | Method / Proto | Path | Purpose |
|---|---|---|---|
| FastAPI (`:8000`) | `GET` | `/ml/health` | Device, loaded models & calibrated thresholds |
| FastAPI (`:8000`) | `POST` | `/ml/enroll` | Quality gate + embeddings for all 3 tiers + waveform peaks |
| FastAPI (`:8000`) | `POST` | `/ml/verify` | Full-utterance + chunk timeline verification |
| FastAPI (`:8000`) | `WS` | `/ml/ws/verify` | Real-time 16 kHz Float32/Int16 PCM streaming verdicts |
| FastAPI (`:8000`) | `GET` | `/ml/metrics` | Evaluation JSON (`reports/metrics.json`) |
| Express (`:5000`) | `GET/POST/DELETE` | `/api/speakers` | MongoDB speaker profile management |
| Express (`:5000`) | `POST` | `/api/verify/file` | File verification + MongoDB session logging |
| Express (`:5000`) | `WS` | `/ws/verify/:speakerId` | Authenticated WS proxy -> FastAPI + audit persistence |
| Express (`:5000`) | `GET` | `/api/sessions` | Paginated MongoDB audit history |

### 6. Automated Tests & Linting
```powershell
.\.venv\Scripts\pytest.exe tests\ -v     # 13/13 passing
.\.venv\Scripts\ruff.exe check src ml_service scripts tests
cd web\client; npm run build             # TypeScript + Vite production build
```

### 7. Deploying to Vercel (Vercel Services — Beta)
[`vercel.json`](./vercel.json) configures all three services in **one Vercel project** using **Vercel Services** *(Beta on all plans)* with private service bindings (`ML_API_URL` injected automatically into the Express gateway):
- **`frontend`** (`web/client`, Vite React SPA)
- **`gateway`** (`web/server`, Express + MongoDB + WebSocket proxy)
- **`ml`** (`.`, FastAPI `ml_service.main:app`, lean CPU `requirements.txt` + pre-trained `checkpoints/mfcc_tdnn.pt` + 4 bundled sample clips in `data/samples/`)

**Environment Variables (Optional):**
- `MONGODB_URI`: MongoDB Atlas connection string for durable cloud persistence *(if omitted, falls back cleanly to `/tmp` ephemeral JSON storage)*.
- `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`: Optional flag enabling up to `5 GB` Python bundle limit if needed.

**Deploy via Dashboard (recommended):** Import the GitHub repo in Vercel, set **Root Directory** to `task1_speaker_verification`, add `MONGODB_URI` (optional), and click **Deploy**.

**Deploy via CLI:**
```powershell
npm i -g vercel
vercel login
cd E:\Projects\ATLANTASYS\task1_speaker_verification
vercel --prod
```
