# ATLANTA — AI & ML Intern Final Practical Task

Monorepo containing the practical task submissions for **ATLANTA (Innovative IOT Solutions)**.

## Tasks

| Task | Directory | Status | Headline Results |
|---|---|---|---|
| **Task 1: Speaker Verification** | [`task1_speaker_verification/`](./task1_speaker_verification/README.md) | Complete & Verified | **Custom MFCC-TDNN:** `87.40%` Acc, `0.8571` F1, `0.9697` AUC, `8.80%` EER (`6.8 ms` GPU) • **Pretrained WeSpeaker ONNX:** `99.15%` Acc, `0.9915` F1, `0.75%` EER • Full FastAPI + MERN + CLI stack • [Walkthrough Video](./task1_speaker_verification/docs/Task1_Speaker_Verification_Walkthrough.mp4) |
| **Task 2: Number Plate Recognition** | `task2_number_plate_recognition/` | Pending | Detection + alphanumeric OCR |

## Quick Start (Task 1)

See [`task1_speaker_verification/README.md`](./task1_speaker_verification/README.md) for architecture, dataset splits, evaluation figures, CLI usage, and launching the full-stack FastAPI + MERN console (`run_dev.ps1`).
