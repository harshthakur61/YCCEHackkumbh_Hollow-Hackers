# MED-04 — Product Requirements & Technical Architecture Document (`PRD.md`)

**Project:** MED-04 Bidirectional Indian Sign Language (ISL) Telehealth Bridge  
**Team / Repo:** Hollow-Hackers · `https://github.com/harshthakur61/YCCEHackkumbh_Hollow-Hackers`  
**Target Hardware:** Apple Silicon MacBook Air M5 (16 GB Unified Memory, `mps` PyTorch acceleration) + second LAN laptop for live 2-machine WebRTC calls  
**Last Updated:** 2026-12-19

---

## 1. Product Overview & Objectives

### 1.1 Problem Statement
Deaf and hard-of-hearing patients who communicate in Indian Sign Language (ISL) face severe communication barriers during remote medical consultations. Existing video-call tools lack real-time sign-to-speech translation and accessible clinical feedback loops.

### 1.2 Target Users & Core Goals
- **Patients (Deaf / ISL users, `/patient`):** Feel safe within 3 seconds in a bright, low-glare interface; see a clear shoulder-and-hands framing guide; sign continuously without pressing extra buttons; read WCAG AAA (`>= 7:1`, `>= 24px` resizable) live doctor captions alongside ISL sign playback.
- **Doctors (English-speaking clinicians, `/doctor`):** View the Patient video as the hero tile; scan timestamped reconstructed clinical English (`"Patient said"`); verify uncertain predictions via safety confirmation gates (`Confirm` / `Ask patient to repeat`); speak naturally via `en-IN` streaming speech-to-text.
- **Dataset Recorders (`/record`):** Consented keypoint capture utility for isolated signs and optional NMM phrase clips (strictly isolated from official INCLUDE training/evaluation).

### 1.3 Hard Latency & Integrity Targets
- **Patient-to-Doctor (P2D):** `<= 1.5 s` from end of signing phrase to Doctor clinical text + TTS.
- **Doctor-to-Patient (D2P):** `<= 1.2 s` from end of Doctor speech segment to Patient high-contrast caption + ISL playback.
- **Per-Window Model Inference:** `< 20 ms` on MacBook Air M5 (`mps` / CPU).
- **Hard Rules:** No static A–Z fingerspelling demos, no pre-canned judge lookup buttons, no LLM in the real-time path, no signer/test-set leakage, and no video proxying through FastAPI.

---

## 2. Chronological Execution History (Steps Executed to Date)

1. **Repo & Specifications Bootstrap:** Added `docs/TECHSTACK.md`, `docs/ARCHITECTURE_AND_CONTRACTS.md`, and `docs/RUBRIC_AND_EVAL.md` defining hardware, latency budgets, JSON/binary contracts, and judging criteria.
2. **Phase 1 — 2-Machine LAN WebRTC Bridge:**
   - Implemented room-based WebSocket signaling (`/ws/signaling/{room_id}`) in `backend/signaling.py` and `backend/main.py` with stale-peer replacement (close code `4000`) and LAN CORS.
   - Built native browser `RTCPeerConnection` + ordered `RTCDataChannel` (`frontend/src/services/webrtc.ts`, `signaling.ts`) with Vite HTTPS (`@vitejs/plugin-basic-ssl`) on `:5173` so `getUserMedia()` works across LAN IPs.
3. **Phase 2 — Browser MediaPipe & Persistent Keypoint Streaming:**
   - Integrated `@mediapipe/tasks-vision` (`HandLandmarker` + `PoseLandmarker` lite, `delegate: "GPU"`) at `640x480` throttled to `15 FPS` with shoulder-midpoint centering and shoulder-width scaling.
   - Added persistent `/ws/inference/{room_id}` WebSocket (`backend/inference_ws.py`, `frontend/src/services/inferenceWs.ts`).
4. **Phase 3–5 — Continuous ISL Recognition, Clinical Grammar & D2P Return Path:**
   - Implemented `ClinicalGRUModel` (`backend/recognition.py`), deterministic SOV-to-clinical-English reconstruction (`backend/clinical.py`), confidence gating (`backend/confidence.py`), `en-IN` `window.speechSynthesis` TTS, Web Speech API STT (`frontend/src/services/speech.ts`), WCAG AAA `CaptionPanel`, and `SignPlayback` Digital ISL Avatar.
5. **Latency & Accuracy Optimization Pipeline:**
   - **Per-Stage Instrumentation:** Added frame-level timestamps (`t_capture`, `t_mp_done`, `t_ws_send`, `t_ws_recv`, `t_model_start`, `t_model_end`, `t_gloss_emit`, `t_clinical_done`, `t_recv`, `t_tts_start`), 10-sample median NTP clock-offset sync, `backend/test_latency.py`, and the `[L]` `LatencyOverlay`.
   - **Web Worker & Binary Framing:** Moved MediaPipe extraction into `frontend/src/workers/mediapipe.worker.ts` (`ImageBitmap` transfer, frame-skipping when behind, automatic main-thread GPU fallback) and switched keypoint transport to `44`-byte `'MED4'` binary `Float32Array` frames.
   - **Full AI4Bharat INCLUDE Ingestion & Parity:** Downloaded all `44` parts (`52.85 GB`, `4,284` videos across `263` classes) via `backend/download_include.py`; extracted `152`-dim and `144`-dim (`--no-face`) keypoints via `backend/prepare_include.py` with verified Python ↔ TypeScript parity (`backend/test_parity.py`); built `NO_SIGN` rest/transition segments (`200` train, `60` test).
   - **Clinical Vocabulary Audit:** Audited all 263 INCLUDE classes (`evaluation/vocab_proposal.md`), backed up the original lexicon (`assets/clinical_vocabulary.original.json`), and finalized 12 unambiguous Patient-to-Doctor clinical phrases across 22 INCLUDE glosses (`assets/clinical_vocabulary.json`).
   - **Sliding-Window Streaming Recognizer:** Replaced pause/full-window triggers with `WINDOW=24`, `STRIDE=3`, `AGREE_N=2`, `COOLDOWN_MS=450`, and `EMA_ALPHA=0.65` (`backend/config.py`), then tuned `END_SILENCE_MS` from `550 ms` to `1100 ms` so users can naturally chain 2–5 signs into a single clinical sentence.
   - **M5 `mps` Training & Clinical-Only Live Model:** Trained 263-class `152`-dim (`clinical_gru.pt`) and `144`-dim (`clinical_gru_144.pt`) models, plus a focused **23-class clinical-only `144`-dim model** (`clinical_gru_only_144.pt`, 22 clinical glosses + `NO_SIGN`) wired as the live recognizer in `backend/inference_ws.py` (`78.79%` held-out clinical Top-1).
   - **Facial NMM Module (Built, Evaluated & Disabled Live):** Implemented parallel 20-dim NMM extraction (`'MED5'`, `backend/nmm.py`, `backend/prepare_nmm.py`, `backend/train_nmm.py`), evaluated on `14,221` INCLUDE frames, and then disabled live face tracking (`DEFAULT_INCLUDE_FACE = false` + `144`-dim hands/pose model) per user preference for cleaner UX and higher sign accuracy.
6. **Option 04 Frontend Redesign (UI Forge):**
   - Locked `design-contract.md` and `DESIGN.md` using Sanzo Wada `SW-281` adapted into a bright 2D clinical light theme (`#F5F8FA` ground, `#FFFFFF` cards, `#005770` primary blue, `#006B64` connected teal), passed `anti-slop-preflight.mjs` (`exit 0`), and rebuilt all pages and components (`AppShell`, `ui/` 9-state primitives, token-only CSS with zero hardcoded colors).

---

## 3. System Architecture & Data Flow

```mermaid
flowchart LR
  subgraph Patient["Patient Station (/patient)"]
    WEBCAM["Webcam 640x480 @ 15 FPS"] --> WORKER["mediapipe.worker.ts (Hand + Pose Lite GPU)"]
    WORKER -->|"44B 'MED4' header + 144 float32 (620 B)"| WS_INF
    CAP["CaptionPanel (WCAG AAA >= 7:1, 24-36px)"]
    AVT["SignPlayback (Video / 2D Digital Avatar)"]
  end

  subgraph Backend["FastAPI Server (MacBook Air M5, :8000)"]
    WS_SIG["/ws/signaling/{room_id}"]
    WS_INF["/ws/inference/{room_id}"]
    GRU["ClinicalGRUModel (mps, 144-dim, 23 classes)"]
    CLIN["clinical.py (SOV -> English) + confidence.py"]
    WS_INF -->|"asyncio.to_thread"| GRU --> CLIN
  end

  subgraph Doctor["Doctor Console (/doctor)"]
    DP["DoctorPanel (Transcript + Safety Gate)"]
    TTS["speechSynthesis (en-IN)"]
    STT["Web Speech API STT (en-IN)"]
    DP --> TTS
  end

  WEBCAM <-->|"Native WebRTC P2P Video/Audio + DataChannel"| Doctor
  Patient <-->|"SDP / ICE"| WS_SIG
  Doctor <-->|"SDP / ICE"| WS_SIG
  CLIN -->|"partial_glosses & isl_prediction"| DP
  STT -->|"doctor_caption"| WS_INF
  WS_INF -->|"interim / final text"| CAP
  WS_INF -->|"final text"| AVT
```

### 3.1 Binary Frame Contract (`'MED4'`, 620 Bytes)
- **Header (`44` bytes, little-endian `<4sBBHI4d`):**
  - Magic `"MED4"` (`4B`), version `1` (`1B`), flags (`1B`), `feature_dim = 144` (`2B`), `frame_id` (`4B`), `t_capture` (`8B`), `t_mp_done` (`8B`), `t_ws_send` (`8B`), `t_clock_offset_ms` (`8B`).
- **Payload (`144` float32 = `576` bytes):**
  - `[0..62]`: Hand 0 (`21 × (x, y, z)`)
  - `[63..125]`: Hand 1 (`21 × (x, y, z)`)
  - `[126..143]`: Upper-body Pose (`6 × (x, y, z)` for shoulders `11, 12`, elbows `13, 14`, wrists `15, 16`)
- *(Note: `'MED5'` 48-byte header + optional 20-dim NMM block and JSON `"landmarks"` remain backward-compatible in `inference_ws.py`.)*

### 3.2 Prediction Payload (`isl_prediction`)
```json
{
  "type": "isl_prediction",
  "frame_id": 128,
  "timestamps": { "t_capture": 0, "t_mp_done": 0, "t_ws_send": 0, "t_ws_recv": 0, "t_model_start": 0, "t_model_end": 0, "t_gloss_emit": 0, "t_clinical_done": 0 },
  "glosses": ["I", "HOSPITAL"],
  "sentence": "I am at the hospital.",
  "confidence": 0.91,
  "status": "confirmed_auto",
  "latency_ms": 1120,
  "timestamp": 1766040000543
}
```

---

## 4. Core Logical & Algorithmic Implementation

### 4.1 Distance- & Position-Invariant Keypoint Normalization (`mediapipe.ts` & `prepare_include.py`)
Given left shoulder $L = (x_{11}, y_{11}, z_{11})$ and right shoulder $R = (x_{12}, y_{12}, z_{12})$:
- **Center:** $C = \frac{L + R}{2}$ (fallback $(0.5, 0.5, 0.0)$ if pose shoulders are missing)
- **Torso Scale:** $s = \max(\|(x_{11} - x_{12}, y_{11} - y_{12})\|_2, 0.05)$
- **Normalized Coordinate:** $\tilde{p}_i = \frac{p_i - C}{s}$ with non-finite values sanitized to `0.0`.
- **Ablation Proof:** Removing this normalization drops INCLUDE test Top-1 accuracy by **`-33.58%`** (`73.04%` → `39.46%`).

### 4.2 Streaming Segmentation State Machine (`backend/recognition.py`)
1. **Motion Energy Gate:** Computes frame-to-frame L2/mean delta over hand + wrist landmarks (`MOTION_ACTIVE_THRESHOLD = 0.015`).
2. **Sliding-Window Trigger:** While active, runs `ClinicalGRUModel` every `STRIDE = 3` frames on the trailing `WINDOW = 24` frames (`~1.6 s` at `15 FPS`).
3. **Model Architecture (`ClinicalGRUModel`):**
   `Linear(144, 128) → LayerNorm → GELU → 2-layer GRU(128, dropout=0.25) → [MeanPool ∥ MaxPool] (256) → LayerNorm → Dropout(0.25) → Linear(256, num_classes)`.
4. **Smoothing & Agreement:** Light 2-step EMA (`EMA_ALPHA = 0.65`) over softmax probabilities; emits a gloss only when `AGREE_N = 2` consecutive triggers predict the same non-`NO_SIGN` label with confidence `>= 0.45`, subject to `COOLDOWN_MS = 450`.
5. **Multi-Sign Chaining & Finalization:** Returning hands to rest clears `last_emitted_gloss` (allowing repeated signs after a pause). Once hands stay idle for `END_SILENCE_MS = 1100 ms` (or reach `5` glosses), `phrase_ready` fires and sends all accumulated glosses together as one sentence.

### 4.3 Deterministic Clinical Grammar & Safety Gate (`clinical.py`, `confidence.py`)
- **SOV-to-English Reconstruction:** Maps subject (`I`, `FAMILY`, `MOTHER`, `FATHER`, `CHILD`, `BABY`, `DOCTOR`), predicate/state (`SICK`, `ALRIGHT`, `HEALTHY`, `COLD`, `HOT`, `GOOD`, `BAD`), place (`HOSPITAL`, `BED`), and time (`TODAY`, `YESTERDAY`, `MORNING`, `EVENING`, `NIGHT`, `MONDAY`) using deterministic tense (`was` for `YESTERDAY`, `am`/`is` otherwise) and function words only (`my`, `at the`, `in the`, `and`, `with`).
- **Confidence Gating:**
  - `>= 0.80` → `confirmed_auto` (green badge + auto `en-IN` TTS)
  - `0.45 – 0.79` → `needs_confirmation` (yellow badge + auto `en-IN` TTS)
  - `< 0.45` → `unknown` (`"Unclear sign — please repeat"` + manual **Confirm & Speak** / **Ask patient to repeat** buttons, `should_tts=False`)

---

## 5. Measured Benchmarks & Verification

| Benchmark / Check | Measured Result | Scope & Notes |
| :--- | :---: | :--- |
| **INCLUDE 263-Class (`152`-dim w/ face)** | `73.04%` Top-1 / `89.95%` Top-3 | `816` official test clips; Clinical subset (`66` clips): `66.67%` Top-1 |
| **INCLUDE 263-Class (`144`-dim `--no-face`)** | `75.25%` Top-1 / `91.42%` Top-3 | `816` test clips; Clinical subset (`66` clips): `75.76%` Top-1 |
| **Live 23-Class Clinical-Only (`144`-dim)** | **`78.79%` Top-1** | `66` official clinical test clips; Dev Top-1 `84.21%` |
| **`NO_SIGN` Transition Rejection** | **`98.33%`** | `59 / 60` held-out test transition/rest clips rejected |
| **Model Inference Speed (`mps` M5)** | `2.24 ms` mean / `2.97 ms` p95 | Isolated window; streaming WS replay `5.17 ms` mean |
| **P2D / D2P Streaming Latency** | `815.93 ms` (3-sign replay) / `0.32 ms` D2P relay | Measured via `test_latency.py` with NTP clock sync |
| **Frontend Build & Contrast** | `0` TS/Vite errors; `18.72:1` / `14.20:1` captions; `8.09:1` primary CTA | Verified via `npm run build`, WCAG contrast audit, & `anti-slop-preflight.mjs` |

---

## 6. Key Repository Files

- **Backend:** `backend/main.py`, `backend/signaling.py`, `backend/inference_ws.py`, `backend/config.py`, `backend/recognition.py`, `backend/clinical.py`, `backend/confidence.py`, `backend/train_include.py`, `backend/prepare_include.py`, `backend/download_include.py`.
- **Frontend:** `frontend/src/App.tsx`, `frontend/src/styles/{tokens,components}.css`, `frontend/src/components/ui/*`, `frontend/src/pages/{Patient,Doctor,Record}.tsx`, `frontend/src/components/{VideoCall,PatientCamera,DoctorPanel,CaptionPanel,SignPlayback,LatencyOverlay}.tsx`, `frontend/src/services/{webrtc,signaling,mediapipe,inferenceWs,speech}.ts`, `frontend/src/workers/mediapipe.worker.ts`.
- **Assets, Evaluation & Design Memory:** `assets/clinical_vocabulary.json`, `evaluation/metrics.py`, `EVAL_REPORT.md`, `design-contract.md`, `DESIGN.md`, `PRD.md`.
