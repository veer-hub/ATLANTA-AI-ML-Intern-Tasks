# Walkthrough Video Narration Script — Task 2 (ANPR System)

**Voice:** `en-US-ChristopherNeural` (authoritative, natural studio pacing at `+0%` rate adjustment, normalized to `-16 LUFS`, `192 kbps` AAC stereo).  
**Video:** [`Task2_ANPR_Walkthrough.mp4`](./Task2_ANPR_Walkthrough.mp4)

---

### 01 · Introduction & Architecture Overview
> Hello! Welcome to the walkthrough of my Automatic Number Plate Recognition System, built for the ATLANTA AI and ML Intern final practical task. Optimized for Indian High-Security Registration Plates, two-line layouts, and Bharat BH-Series plates across all thirty-six states and union territories — with safe international fallback — the system combines a custom fine-tuned YOLOv11-nano detector, perspective and adaptive lighting rectification, a custom PyTorch CRNN-CTC recognizer, and multi-frame temporal voting inside a full-stack console.

### 02 · Live Workbench — Indian Image Detection & Crop Pipeline Inspector
> Here is the live ATLANTA ANPR Console running on CUDA GPU inference and connected directly to MongoDB. On the left we have image, video, and live webcam modes, model tier switching, confidence thresholds, and toggles for rectification, adaptive CLAHE, and Indian HSRP grammar correction. Let us quick-load Indian road two — a dark, tilted real-world photo. In one pass, our custom YOLOv11-nano detector locates the plate, straightens the negative nine point nine degree tilt, brightens the low-light crop, and decodes the plate with the blue IND strip, state badge, and all three visual crop stages side by side.

### 03 · Multi-Plate Scene & Multi-Tier Switching
> Next, let us load Indian road one, a crowded parking scene with multiple vehicles at different angles. Switching the model tier dropdown straight to our pretrained Fast-ALPR ONNX benchmark lets reviewers compare our custom-trained Indian pipeline against off-the-shelf global weights live in the same interface — with full stage-by-stage latency readouts for detection, rectification, and OCR.

### 04 · Video Tracking & Temporal Consensus Voting
> Now let us switch to video mode and run our bundled demo traffic clip. Every frame flows through IoU-based multi-object tracking and confidence-weighted consensus voting requiring at least three frame votes to eliminate single-frame flicker. Across one hundred twenty frames, the system produces browser-ready H.264 annotated playback and deduplicates raw detections down to seven confirmed vehicle sightings — resolving UP 84 AE 9889 at ninety point one percent confidence and KL 35 F 4337 at eighty-six percent, each saved with its sharpest crop preview.

### 05 · Benchmarks, Ablation & Lighting/Angle Stress Suite
> Switching to the Benchmarks tab displays our unbiased, zero-leakage evaluation. Our fine-tuned YOLOv11-nano reaches ninety-eight point one percent mAP at zero point five with ninety-eight point two percent recall at fifty-two point five frames per second end-to-end. On strictly unseen real Indian plates grouped by plate text, our custom CRNN-CTC achieves seventy-five point six percent exact match, ninety-three point six percent character accuracy, and ninety-three point two percent Indian format validity — far ahead of both the classical OpenCV baseline and global pretrained Fast-ALPR weights. Our stress suite confirms adaptive gamma and LAB-CLAHE boost normal reads by three point four percent, low-light by eight point four percent, and glare by three point three percent. Clicking any of the five generated figures opens a crisp full-resolution zoom view.

### 06 · MongoDB Sightings Audit Log & Live Filtering
> The Sightings Log tab reads directly from MongoDB. Every image, video, and live webcam read we ran is persisted with its crop thumbnail, plate badge, state code, source mode, active tier, lighting action, confidence, and timestamp. Typing UP into the search bar filters the MongoDB records live, and the header toggle switches smoothly between dark and light console themes.

### 07 · FastAPI Swagger & Standalone CLI
> Behind the React and Express gateway sits a documented FastAPI microservice on port eight thousand exposing health, sample listing, image detection, tracked video processing, metrics, and WebSocket streaming endpoints. The same pipeline also powers a standalone CLI script for single images, folders, H.264 MP4 output, CSV or JSON logs, and live webcam capture.

### 08 · Verification Summary & Closing
> All sixteen automated pytest tests pass with zero warnings, ruff reports zero lint issues, the TypeScript and Vite production build is clean, and live browser verification returned forty-two out of forty-two HTTP two hundred responses with zero console errors. Everything launches locally from a single PowerShell script. Thank you for watching!
