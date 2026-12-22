# ATLANTA — AI & ML Intern Final Practical Task

Monorepo containing both practical task submissions for **ATLANTA (Innovative IOT Solutions)**.

## Tasks

| Task | Directory | Status | Headline Results |
|---|---|---|---|
| **Task 1: Speaker Verification** | [`task1_speaker_verification/`](./task1_speaker_verification/README.md) | Complete & Verified | **Custom MFCC-TDNN:** `87.40%` Acc, `0.8571` F1, `0.9697` AUC, `8.80%` EER (`6.8 ms` GPU) • **Pretrained WeSpeaker ONNX:** `99.15%` Acc, `0.9915` F1, `0.75%` EER • Full FastAPI + MERN + CLI stack • [Walkthrough Video](./task1_speaker_verification/docs/Task1_Speaker_Verification_Walkthrough.mp4) |
| **Task 2: Number Plate Recognition (ANPR)** | [`task2_number_plate_recognition/`](./task2_number_plate_recognition/README.md) | Complete & Verified | **Custom YOLOv11n:** `98.13%` `mAP@0.5`, `98.21%` Recall (`13.5 ms`) • **Custom CRNN-CTC:** `75.57%` Exact-Match (`76.70%` w/ CLAHE), `6.36%` CER (`93.64%` Char Acc, `3.5 ms`, `93.18%` Indian Valid) • **52.5 FPS** E2E • Low-light `+8.4%` EM • Full FastAPI + MERN + CLI stack • [Walkthrough Video](./task2_number_plate_recognition/docs/Task2_ANPR_Walkthrough.mp4) |

## Quick Start

- **Task 1:** See [`task1_speaker_verification/README.md`](./task1_speaker_verification/README.md) (`.\run_dev.ps1` or CLI).
- **Task 2:** See [`task2_number_plate_recognition/README.md`](./task2_number_plate_recognition/README.md) (`.\run_dev.ps1` or CLI).
