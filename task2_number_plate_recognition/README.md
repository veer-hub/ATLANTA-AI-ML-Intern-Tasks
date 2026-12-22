# Task 2 — Automatic Number Plate Recognition (ANPR) System

End-to-end **Automatic Number Plate Recognition (ANPR / ALPR)** system built for the **ATLANTA (Innovative IOT Solutions) — AI & ML Intern Final Practical Task**.

Optimized for **Indian HSRP** (single-line & two-line) and **Bharat (BH) Series** plates across all 36 official State/UT codes — with safe international alphanumeric fallback — supporting still images, batch folders, video streams with temporal voting, live webcam WebSockets, a FastAPI microservice, an Express + MongoDB gateway, and a React + Vite + TypeScript operator console.

## Live Deployment & Walkthrough Video

- **Live Web App (Vercel Services):** https://numberplaterecognitiontask2.vercel.app *(3-tier ONNX serving, 6 bundled samples, 35 pre-seeded sightings, MongoDB Atlas auto-seed ready via `MONGODB_URI`)*
- **Full Narrated Walkthrough (`04:37`, `1280×720`, `en-US-ChristopherNeural`):** [`docs/Task2_ANPR_Walkthrough.mp4`](./docs/Task2_ANPR_Walkthrough.mp4)
- **Narration Script:** [`docs/walkthrough_script.md`](./docs/walkthrough_script.md)

---

## Architecture

```text
Offline ML Pipeline (RTX 3060 6 GB GPU)
  keremberke/license-plate-object-detection (6,176 train / 1,765 val / 882 test full-vehicle scenes)
  zenitsu09/indian-number-plate (1,709 real tight Indian crops, 965 unique texts, grouped zero-leakage)
  Dataclusterlabspvtltd/indian-number-plates-dataset (20 HD unseen Indian road images / 25 plates)
  + 4,000 synthetic Indian HSRP / BH-Series / 2-line OCR crops (train-only)
       │
       ▼  4-Stage Modular ANPR Pipeline
  [1. Detection]      Tier 1: OpenCV Blackhat + Sobel-X morphology baseline
                      Tier 2: Custom fine-tuned YOLOv11n (PyTorch + ONNX, 5.24 MB / 10.1 MB)
                      Tier 3: Pretrained open-image-models YOLOv9t-640 ONNX
       │
       ▼
  [2. Rectification]  Gated 4-point quad perspective warp (area >= 62%, |angle| >= 5.5°)
                      Hough weighted-median skew deskew + Sobel-X border trimming
                      Adaptive gamma (low-light < 85 / glare > 185) + LAB CLAHE
                      Bimodal valley check for Indian 2-line plate split & stitch
       │
       ▼
  [3. OCR]            Tier 1: Contour-segmented HOG/pixel LogisticRegression baseline
                      Tier 2: Custom PyTorch CRNN-CTC (1.91M params, BiGRU-CTC + ONNX export)
                      Tier 3: Pretrained fast-plate-ocr (`cct-xs-v2-global-model` ONNX)
       │
       ▼
  [4. Post-Process]   IND hologram strip removal + positional confusion fixer (0/O, 1/I, 8/B, 5/S)
                      Indian HSRP (36 State/UT + legacy codes) & BH-Series validator + generic fallback
                      Video Engine: IoU tracker + confidence-weighted temporal consensus (>= 3 votes)

Serving & Interfaces
  CLI (`scripts/run_anpr.py`)         Image / Folder / Video (H.264 MP4 + CSV/JSON) / Webcam
  FastAPI ML Service (`:8000`)        REST + WebSocket (`/ml/detect-image`, `/ml/process-video`, `/ml/ws/stream`)
  Express + MongoDB Gateway (`:5000`) Sightings audit persistence (JSON fallback) + WS proxy
  React + Vite + TS Console (`:5173`) Workbench (Crop Inspector), Benchmarks, Sightings Log
```

---

## Dataset & Zero-Leakage Integrity

All datasets are **public and ungated on Hugging Face** and reproduced via `scripts/download_data.py`.

| Role | Source | Split / Size | Leakage Guard |
|---|---|---:|---|
| **Full-Vehicle Detection** | `keremberke/license-plate-object-detection` | `6,176` train / `1,765` val / `882` test | Official split + SHA-256 deduplication |
| **Real Indian Plate OCR** | `zenitsu09/indian-number-plate` | `1,313` train (`772` unique) / `219` val (`96`) / `176` test (`97`) | **Grouped strictly by `plate_text`** + SHA-256 zero-overlap |
| **Synthetic Indian OCR** | `src/data/synthetic_plates.py` | `4,000` crops (HSRP, BH, 2-line, white/yellow/EV) | **Train-only** (never in val/test) |
| **Unseen Real Indian E2E** | `Dataclusterlabspvtltd/indian-number-plates-dataset` | `20` HD images (`25` labeled boxes) | Zero SHA-256 overlap with train/val |

> **Data quality audit note:** During verification, two candidate public Hugging Face datasets were inspected visually and **deliberately excluded**: `atul10/numberplate_ocr_v2` (contained YOLO bbox coordinates rather than plate strings) and `sonnetechnology/license-plate-text-recognition-full` (contained noisy receipt pseudo-labels such as `TOTAL85325` and uncropped car-rear frames).

---

## Evaluation Results

### 1. License Plate Detection (Held-Out Test Split, `n = 220` images / `223` plates)

| Tier | `mAP@0.5` | `mAP@0.5:0.95` | Precision | Recall | F1 | Mean IoU | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 1: Classical OpenCV** | `26.56%` | `10.54%` | `22.71%` | `53.36%` | `31.86%` | `0.676` | `3.9 ms` |
| **Tier 2: Custom YOLOv11n (Fine-Tuned)** | **`98.13%`** | **`71.11%`** | `96.90%` | **`98.21%`** | **`97.55%`** | **`0.839`** | **`13.5 ms`** |
| **Tier 3: Pretrained YOLOv9t-640 (ONNX)** | `96.39%` | `64.11%` | **`97.29%`** | `96.41%` | `96.85%` | `0.806` | `48.3 ms` |

*(Full 1,765-image Ultralytics validation set at best epoch: `P = 0.980`, `R = 0.963`, `mAP@0.5 = 0.977`, `mAP@0.5:0.95 = 0.685`, `2.0 ms` raw GPU inference.)*

### 2. Plate OCR (Strictly Unseen Real Indian Crops, `n = 176` / `97` unique plates)

| Tier | Exact-Match | 95% Bootstrap CI | CER | Char Acc (`1 - CER`) | Indian Valid Rate | OCR Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Tier 1: Classical Contour + LogReg** | `8.52%` | `[4.5%, 12.5%]` | `50.92%` | `49.08%` | `6.25%` | `1.5 ms` |
| **Tier 2: Custom PyTorch CRNN-CTC** | **`75.57%`** | **`[69.9%, 81.8%]`** | **`6.36%`** | **`93.64%`** | **`93.18%`** | **`3.5 ms`** |
| **Tier 3: Pretrained `fast-plate-ocr` ONNX** | `27.84%` | `[21.0%, 34.7%]` | `21.98%` | `78.02%` | `36.36%` | `2.5 ms` |

*(Custom CRNN-CTC ONNX export verified at `max_diff = 8.58e-06` parity against PyTorch. End-to-end Tier 2 pipeline throughput: **`19.03 ms / frame` (`52.5 FPS`)**.)*

### 3. Ablation Study (Tier 2: Custom YOLOv11n + CRNN-CTC)

| Pipeline Stage | Exact-Match | CER | Char Acc | Indian Valid Rate |
|---|---:|---:|---:|---:|
| Raw Crop (Baseline) | `76.14%` | `5.72%` | `94.28%` | `88.07%` |
| **+ Rectification & Adaptive CLAHE** | **`76.70%`** | `6.30%` | `93.70%` | `89.20%` |
| **+ Indian HSRP / BH Grammar Fix** | `75.57%` | `6.36%` | `93.64%` | **`93.18%`** |

### 4. Lighting, Glare, Angle & Blur Stress Suite (Tier 2, `n = 120` real Indian crops)

| Condition | Raw Exact-Match | Enhanced + Grammar EM | Δ EM | Raw CER | Enhanced CER |
|---|---:|---:|---:|---:|---:|
| **Normal** | `70.8%` | **`74.2%`** | **`+3.4%`** | `7.0%` | `7.0%` |
| **Low-Light / Night** | `63.3%` | **`71.7%`** | **`+8.4%`** | `10.0%` | **`9.5%`** |
| **Glare / Overexposed** | `34.2%` | **`37.5%`** | **`+3.3%`** | `25.4%` | **`25.3%`** |
| **Tilt ±15°** | `35.8%` | `24.2%` | `-11.6%` | `26.1%` | `38.7%` |
| **Tilt ±30°** | `0.0%` | **`2.5%`** | **`+2.5%`** | `82.4%` | **`71.7%`** |
| **Motion Blur** | `35.8%` | `35.8%` | `0.0%` | `28.2%` | `31.0%` |

*(Key insight: adaptive gamma + LAB CLAHE delivers strong gains on Normal `+3.4%`, Low-Light `+8.4%`, and Glare `+3.3%`, while extreme ±15–30° tilt highlights why 4-point corner keypoint regression detectors are the natural next upgrade.)*

### 5. Strictly Unseen Real-World Indian Road E2E (`DataCluster Labs`, `n = 20` HD images / `25` plates)

| Tier | Det Recall@0.5 | E2E Exact-Match | E2E CER | Avg Total Latency |
|---|---:|---:|---:|---:|
| **Tier 1: Classical OpenCV** | `20.0%` | `0.0%` | `94.3%` | `42.7 ms` |
| **Tier 2: Custom YOLOv11n + CRNN-CTC** | `64.0%` | **`32.0%`** | `49.6%` | **`55.2 ms`** |
| **Tier 3: Pretrained Fast-ALPR ONNX** | **`72.0%`** | `24.0%` | **`41.2%`** | `142.9 ms` |

### Generated Figures (`reports/figures/`)
- ![Detection PR Comparison](reports/figures/detection_pr_comparison.png)
- ![OCR Tier & Ablation](reports/figures/ocr_tier_and_ablation.png)
- ![Robustness Stress Matrix](reports/figures/robustness_stress_matrix.png)
- ![Character Confusion Matrix](reports/figures/char_confusion_matrix.png)
- ![Visual Pipeline Gallery](reports/figures/pipeline_visual_gallery.png)

---

## How to Run

### 1. Environment & Dataset Setup
```powershell
cd task2_number_plate_recognition
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip.exe install -r requirements-dev.txt

# Download & prepare verified zero-leakage datasets + demo clip
.\.venv\Scripts\python.exe scripts\download_data.py
```

### 2. Train & Evaluate
```powershell
.\.venv\Scripts\python.exe src\train_detector.py   # Tier 1 glyph clf + Tier 2 YOLOv11n (.pt/.onnx)
.\.venv\Scripts\python.exe src\train_ocr.py        # Tier 2 custom CRNN-CTC (.pt/.onnx)
.\.venv\Scripts\python.exe src\evaluate.py         # metrics.json + 5 PNG figures
```

### 3. Standalone CLI
```powershell
# Single image inference
.\.venv\Scripts\python.exe scripts\run_anpr.py --image data\samples\indian_road_2.jpg --tier custom_yolo_crnn

# Tracked video stream -> annotated H.264 MP4 + deduplicated JSON sightings
.\.venv\Scripts\python.exe scripts\run_anpr.py --video data\samples\demo_traffic_clip.mp4 --tier custom_yolo_crnn --save-video reports\outputs\cli_demo.mp4

# Live webcam
.\.venv\Scripts\python.exe scripts\run_anpr.py --webcam 0 --tier custom_yolo_crnn
```

### 4. Full-Stack MERN + FastAPI Console
```powershell
cd web\server; npm install; cd ..\client; npm install; cd ..\..
.\run_dev.ps1
```
- **Console UI:** http://localhost:5173 (`Workbench`, `Benchmarks`, `Sightings Log`)
- **Express Gateway:** http://localhost:5000/api/health
- **FastAPI ML Docs:** http://localhost:8000/docs

*(Automatically persists to MongoDB at `mongodb://127.0.0.1:27017/atlanta_task2_anpr`, with clean JSON fallback if MongoDB is offline.)*

### 5. Automated Checks
```powershell
.\.venv\Scripts\pytest.exe tests\ -v                 # 16/16 passing
.\.venv\Scripts\ruff.exe check src ml_service scripts tests
cd web\client; npm run build
```

---

## API Reference

| Service | Method / Proto | Path | Purpose |
|---|---|---|---|
| FastAPI (`:8000`) | `GET` | `/ml/health` | CUDA device & loaded tier status |
| FastAPI (`:8000`) | `GET` | `/ml/samples` | Bundled Indian road images & demo clip |
| FastAPI (`:8000`) | `POST` | `/ml/detect-image` | Multi-plate detection + OCR + Raw/Rectified/CLAHE crop previews |
| FastAPI (`:8000`) | `POST` | `/ml/process-video` | Tracked video processing + H.264 output + deduplicated sightings |
| FastAPI (`:8000`) | `WS` | `/ml/ws/stream` | Live webcam frame streaming + temporal consensus |
| FastAPI (`:8000`) | `GET` | `/ml/metrics` | Full `reports/metrics.json` evaluation payload |
| Express (`:5000`) | `POST` | `/api/detect/image` | Image detection proxy + MongoDB sighting persistence |
| Express (`:5000`) | `POST` | `/api/detect/video` | Video detection proxy + batch sighting persistence |
| Express (`:5000`) | `WS` | `/ws/stream` | Live webcam WS proxy + confirmed sighting persistence |
| Express (`:5000`) | `GET/DELETE` | `/api/sightings` | Searchable/filterable MongoDB audit history |
