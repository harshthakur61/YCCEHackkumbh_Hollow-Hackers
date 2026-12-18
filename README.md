# MED-04 — Bidirectional ISL Telehealth System

Low-latency, peer-to-peer WebRTC telehealth platform bridging Indian Sign Language (ISL) and spoken clinical English between a Patient station and a Doctor console.

## Architecture Overview
- **Video/Audio:** Native browser WebRTC peer-to-peer (never proxied through FastAPI).
- **Signaling (`/ws/signaling/{room_id}`):** Room-based FastAPI WebSocket relay for SDP offers/answers and ICE candidates.
- **Vision (Browser GPU):** `@mediapipe/tasks-vision` (Hand, Pose, Face Landmarkers) running inside a Web Worker (`mediapipe.worker.ts`) at 640×480, throttled to 15 FPS, normalized relative to shoulder center and torso scale (152-dim with face, 144-dim with `--no-face` ablation).
- **Inference Streaming (`/ws/inference/{room_id}`):** Persistent binary `Float32Array` WebSocket (`'MED4'` header) feeding a PyTorch (`mps`/CPU) 2-layer GRU sliding-window recognizer (`backend/recognition.py`, `WINDOW=24`, `STRIDE=3`, `AGREE_N=2`, `END_SILENCE_MS=550`).
- **Clinical Grammar & Safety (`backend/clinical.py`, `backend/confidence.py`):** Deterministic SOV-to-clinical-English reconstruction (function words only) with confidence gating (`>= 0.80` auto-TTS, `0.45–0.79` needs_confirmation + auto-TTS, `< 0.45` unknown with Confirm/Repeat buttons).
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
- **Run reproducible evaluation harness:**
  ```bash
  backend/.venv/bin/python evaluation/metrics.py --seed 42
  ```
