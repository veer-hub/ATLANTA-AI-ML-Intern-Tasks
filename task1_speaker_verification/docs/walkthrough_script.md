# Walkthrough Video Narration Script — Task 1 (Speaker Verification System)

**Voice:** `en-US-ChristopherNeural` (authoritative, natural studio pacing at `0%` rate adjustment, normalized to `-16 LUFS`, `192 kbps` AAC stereo).  
**Video:** [`Task1_Speaker_Verification_Walkthrough.mp4`](./Task1_Speaker_Verification_Walkthrough.mp4)

---

### 01 · Introduction & Overview
> Hello! Welcome to the walkthrough of my Real-Time Speaker Verification System, built for the ATLANTA AI and ML Intern final practical task. Given a short reference recording of any target speaker, the system extracts acoustic features, validates audio quality, and classifies live incoming audio as Target, Non-Target, or Silence — with zero retraining needed to enroll new speakers.

### 02 · Speaker Dropdown & MongoDB Enrollment
> Here is the live ATLANTA Audio Lab console connected to CUDA GPU inference and MongoDB. In Panel One, the Speaker Label dropdown lists all forty unseen LibriSpeech test-clean speakers, previously enrolled labels, or a custom label option for microphone recordings. Let us select LibriSpeech eleven eighty-eight and enroll it with one click. The enrollment quality gate confirms voiced speech duration, extracts embeddings across all three model tiers, renders the waveform preview, and persists the profile in MongoDB.

### 03 · Live Streaming Verification — TARGET
> Now in Panel Two, we select LibriSpeech ten eighty-nine from the Target Speaker dropdown with our custom-trained PyTorch MFCC-TDNN model active. When we simulate a real-time audio stream using another utterance from the same speaker, sixteen kilohertz PCM frames flow over WebSocket through Express into FastAPI's two-second ring buffer. Watch the live waveform, VAD speech ratio, millisecond latency, and smoothed EMA score climb cleanly above the threshold and lock onto Target Speaker.

### 04 · Impostor Rejection & Multi-Tier Switching
> Next, we stream an impostor speaker, eleven eighty-eight, against target ten eighty-nine. The similarity score immediately drops below threshold and classifies every active chunk as Non-Target Speaker. Because embeddings for all three tiers are stored together, we can switch the Model Tier dropdown straight to the pretrained WeSpeaker ECAPA-c512 ONNX benchmark and run a quick single-clip check with ten eighty-nine to verify instant Target Speaker confirmation.

### 05 · Benchmarks & Evaluation Figures
> Switching to the Benchmarks tab displays our unbiased evaluation across two thousand speaker-disjoint trials on forty unseen LibriSpeech test-clean speakers. Our classical MFCC baseline sets the anchor at sixty-eight point seven percent accuracy. Our custom-trained MFCC-TDNN cuts equal error rate from thirty point eight down to eight point eight percent with zero point nine six nine seven ROC-AUC and six point eight millisecond GPU latency, while the pretrained WeSpeaker ONNX tier reaches ninety-nine point one five percent accuracy. Below are the ROC curve, score distributions, confusion matrices, MFCC inspection plot, and direct REST and WebSocket API snippets.

### 06 · MongoDB Verification Audit Log
> The Audit Log tab reads directly from MongoDB. Every real-time WebSocket stream and single-clip check we just ran is recorded with its timestamp, target speaker, streaming mode, active model tier, final verdict, average score, threshold, and inference latency.

### 07 · FastAPI Swagger & System Architecture
> Behind the console sits a documented FastAPI microservice on port eight thousand exposing health, enrollment, dataset-speaker listing, file verification, metrics, and WebSocket streaming endpoints. Together with the React and Express MERN gateway, MongoDB storage, and our standalone command-line verifier, the whole stack runs locally with zero ffmpeg dependency.

### 08 · Verification Summary & Closing
> All thirteen automated pytest tests pass, ruff reports zero lint errors, the TypeScript and Vite production build is clean, and the entire application launches from a single PowerShell script. Thank you for watching!
