# MED-04 — Bidirectional ISL Telehealth System

Low-latency, peer-to-peer WebRTC telehealth platform bridging Indian Sign Language (ISL) and spoken clinical English between a Patient station and a Doctor console.

## Architecture Overview
- **Video/Audio:** Native browser WebRTC peer-to-peer (never proxied through FastAPI).
- **Signaling (`/ws/signaling/{room_id}`):** Room-based FastAPI WebSocket relay for SDP offers/answers and ICE candidates.
- **Vision (Browser GPU):** `@mediapipe/tasks-vision` (Hand, Pose, Face Landmarkers) running inside a Web Worker (`mediapipe.worker.ts`) at 640×480, throttled to 15 FPS, normalized relative to shoulder center and torso scale (152-dim with face, 144-dim with `--no-face` ablation).
- **Inference Streaming (`/ws/inference/{room_id}`):** Persistent binary `Float32Array` WebSocket (`'MED5'` header with optional 20-dim Facial NMM vector alongside the 152/144-dim landmark vector; backward-compatible with `'MED4'` and JSON) feeding a PyTorch (`mps`/CPU) 2-layer GRU sliding-window recognizer (`backend/recognition.py`, `WINDOW=24`, `STRIDE=3`, `AGREE_N=2`, `END_SILENCE_MS=550`) in parallel with `backend/nmm.py`.
- **Clinical Grammar & Safety (`backend/clinical.py`, `backend/confidence.py`):** Deterministic SOV-to-clinical-English reconstruction (function words only) fused with Facial NMM grammar cues (`yn_question`, `wh_question`, `negation`, `emphasis`, `affirmation`). Meaning-changing NMM cues with weak/uncalibrated evidence (`possible=True`) use hedged phrasing and route to Doctor confirmation (`should_tts=False`).
- **Doctor-to-Patient Return Path:** Web Speech API (`en-IN`, interim + final) streamed to WCAG AAA high-contrast captions and local ISL playback / Digital ISL Avatar.
- **Dataset:** Trained and evaluated on [AI4Bharat INCLUDE](https://zenodo.org/records/4010759) (CC BY-NC-SA 4.0).

## Setup

### 1. Backend (Python 3.11)
```bash
/opt/homebrew/bin/python3.11 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

### 2. Frontend (Node.js 20.19+)
```bash
cd frontend
npm install
```

## Running & 2-Machine LAN Testing

1. **Start the FastAPI backend (Terminal 1):**
   ```bash
   backend/.venv/bin/uvicorn main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
   ```
2. **Start the Vite HTTPS dev server (Terminal 2):**
   ```bash
   cd frontend && npm run dev
   ```
3. **Find your MacBook's Wi-Fi IP:**
   ```bash
   ipconfig getifaddr en0
   ```
4. **Open in Google Chrome on both laptops:**
   - **Laptop 1 (Patient):** `https://localhost:5173/patient?room=room-01`
   - **Laptop 2 (Doctor):** `https://<macbook-ip>:5173/doctor?room=room-01`
   - Accept the self-signed local dev certificate warning (`Advanced -> Proceed`).

## Verification & Evaluation
- **Verify recognition engine speed & determinism:**
  ```bash
  backend/.venv/bin/python backend/test_recognition.py --seed 42
  ```
- **Run NMM, parity, clinical fusion, streaming & WebSocket `'MED5'` tests:**
  ```bash
  backend/.venv/bin/python backend/test_parity.py
  backend/.venv/bin/python backend/test_nmm.py
  backend/.venv/bin/python backend/test_clinical.py
  backend/.venv/bin/python backend/test_streaming.py
  backend/.venv/bin/python backend/test_nmm_ws.py
  ```
- **Run reproducible evaluation harness (INCLUDE + NMM):**
  ```bash
  backend/.venv/bin/python evaluation/metrics.py --seed 42 --nmm
  ```

## Facial Non-Manual Markers (NMM)
MED-04 extracts a parallel **20-dim NMM vector** per frame (`16` MediaPipe Face Blendshapes + `yaw/pitch/roll` head Euler angles + `face_present` gate) without altering the 152/144-dim gloss GRU or re-training its weights.

- **How Calibration Works (`/patient`):** At call start, `PatientCamera` silently collects `45` neutral face frames (~3 s, non-blocking) and sends `nmm_calibration` (`mean`, `std`) over `/ws/inference/{room_id}`. Click **Recalibrate** on the patient video tile anytime if lighting or seating shifts. If skipped, the backend falls back to population stats from `14,221` INCLUDE train frames (`backend/models/nmm_population_stats.json`) and caps all NMM confidences to `possible` (`<= 0.68`).
- **Thresholds (`backend/config.py`, tuned on INCLUDE train split only):**
  - `NMM_BROW_RAISE_Z = 1.85`, `NMM_BROW_FURROW_Z = 1.85` (must stay above threshold for `>= 400 ms` and `>= 40%` of valid frames)
  - `NMM_SHAKE_YAW_DEG = 14.0` (`>= 3` zero-crossings for `negation`)
  - `NMM_NOD_PITCH_DEG = 14.0` (`>= 3` zero-crossings for `affirmation`)
  - `NMM_EMPHASIS_Z = 3.20` (`eyeWide`, `jawOpen >= 4.0`, or `browRaise >= 3.5` for `>= 350 ms`)
  - `NMM_STRONG_CONF = 0.72` (below this, meaning-changing tags are marked `possible` and require Doctor confirmation before TTS)
- **Recording Positive NMM Data:** Visit `/record` -> **NMM Phrase Mode** (requires explicit signer consent checkbox) to record `statement`, `yn_question`, `wh_question`, and `negation` clips under `backend/data/nmm/`, then train/compare a linear classifier via `backend/.venv/bin/python backend/train_nmm.py --seed 42`.
- **Known Limitations:** ISL-specific non-manual grammar tendencies must be validated with fluent ISL signers; multi-signer positive NMM F1 is currently `not measured` until consented recordings are collected; strong head rotation (`|yaw| > 35°` or `|pitch| > 30°`), occlusion, or dim lighting gates facial markers to `face_quality = "unavailable"` so meaning is never changed on noisy face tracking.
