# MED-04 Architecture & Data Contracts

## Repository Structure
```text
YCCEHackkumbh_Hollow-Hackers/
├── docs/
│   ├── TECHSTACK.md
│   ├── ARCHITECTURE_AND_CONTRACTS.md
│   └── RUBRIC_AND_EVAL.md
├── frontend/
│   ├── src/
│   │   ├── components/   (VideoCall.tsx, PatientCamera.tsx, DoctorPanel.tsx, CaptionPanel.tsx, SignPlayback.tsx)
│   │   ├── services/     (webrtc.ts, signaling.ts, mediapipe.ts, speech.ts, inferenceWs.ts)
│   │   ├── pages/        (Patient.tsx, Doctor.tsx)
│   │   └── App.tsx
│   └── package.json
├── backend/
│   ├── main.py
│   ├── signaling.py
│   ├── inference_ws.py
│   ├── recognition.py
│   ├── clinical.py
│   ├── confidence.py
│   ├── models/
│   └── requirements.txt
├── assets/
│   ├── isl_videos/
│   └── clinical_vocabulary.json
├── evaluation/
│   ├── test_phrases.json
│   └── metrics.py
├── EVAL_REPORT.md
└── README.md
```

## Feature Vector Contract (Patient Browser -> Backend via `/ws/inference/{room_id}`)
Extract only essential landmarks to minimize payload size and latency:
- Both hands: 21 landmarks x 2 hands (x, y, z) normalized relative to shoulder center and torso scale.
- Upper body pose: shoulders, elbows, wrists (6 landmarks).
- Facial non-manual markers: eyebrow raise, mouth open, head tilt/nod blendshapes.

```json
{
  "type": "landmarks",
  "session_id": "room-01",
  "frame_timestamp": 1766040000123,
  "sequence_number": 125,
  "features": [0.12, 0.35, "...fixed-length float array..."]
}
```

## Prediction & Safety Contract (Backend -> Doctor & Patient via WebSocket)
```json
{
  "type": "isl_prediction",
  "glosses": ["STOMACH", "PAIN", "FEVER"],
  "sentence": "I am experiencing stomach pain and fever.",
  "confidence": 0.91,
  "status": "confirmed_auto | needs_confirmation | unknown",
  "latency_ms": 420,
  "timestamp": 1766040000543
}
```

## Safety & Clinical Grammar Rules
- **SOV-to-Clinical-English:** Map ISL Subject-Object-Verb gloss sequences to natural clinical English using deterministic rules first (optional fast LLM refinement only if latency stays < 1.5s).
- **Confidence Gating:**
  - `>= 0.80`: Display as high-confidence + trigger Doctor TTS.
  - `0.55 - 0.79`: Flag as `needs_confirmation` (yellow badge); require Doctor/Patient confirmation before TTS.
  - `< 0.55`: Return `unknown` ("Unclear sign — please repeat"). Never hallucinate or silently invent clinical details.