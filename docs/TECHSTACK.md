# MED-04 Tech Stack & Low-Latency Guidelines

## Target Hardware
- **Primary Dev & Inference Host:** MacBook Air M5 (10-core CPU, 8-core GPU, 16 GB Unified Memory, macOS).
- **Secondary Test Device:** Second laptop on the same LAN/Wi-Fi for live 2-machine WebRTC testing.
- **Inference Acceleration:** Prefer PyTorch `mps` device or `onnxruntime` (CPU/CoreML) on M5. Keep models lightweight so inference takes <20 ms per window.

## Core Stack
- **Frontend:** React + TypeScript (Vite), Node.js 20.19+, `react-router-dom`, `lucide-react`.
- **Vision (Browser-Side):** `@mediapipe/tasks-vision` (Hand Landmarker, Pose Landmarker, Face Landmarker) running with `delegate: "GPU"` (WebGL) at 640x480, throttled to 15 FPS.
- **Backend:** Single Python 3.11 FastAPI server (`uvicorn`), `websockets`, `numpy`, `pydantic`, `torch` (MPS-enabled). No database; use in-memory session state.
- **Real-Time Transport (Low-Latency Changes):**
  - **Video/Audio:** Native browser WebRTC peer-to-peer (never proxy video through FastAPI).
  - **Signaling & Events:** FastAPI WebSockets (`/ws/signaling/{room_id}`).
  - **Keypoint Streaming:** Persistent WebSocket (`/ws/inference/{room_id}`) instead of HTTP POST to eliminate per-frame request overhead.
- **ISL Recognition:** AI4Bharat `INCLUDE` / `INCLUDE-50` pretrained weights (isolated baseline) + lightweight temporal sequence model (GRU/TCN or sliding-window transition segmenter) trained/evaluated on `ISL-CSLTR` and held-out clinical phrases.
- **Doctor Speech-to-Text (STT):** Browser Web Speech API (`en-IN`, `continuous: true`, `interimResults: true`) with `faster-whisper` backend fallback if needed.
- **Doctor Text-to-Speech (TTS):** Browser `window.speechSynthesis` triggered on confirmed/high-confidence patient sentences.
- **Patient Sign Output:** Preloaded local verified ISLRTC / clinical ISL phrase videos (zero network buffering) synchronized with high-contrast captions.

## Latency Budgets (Hard Targets)
- **Patient-to-Doctor:** <= 1.5 s from end of signing gesture to displayed clinical text + TTS.
- **Doctor-to-Patient:** <= 1.2 s from end of doctor speech segment to synchronized caption + ISL video playback.