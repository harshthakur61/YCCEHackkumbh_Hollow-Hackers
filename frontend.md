# MED-04 Frontend Architecture & UI Reference (`frontend.md`)

Complete technical and functional reference for the **MED-04** React + TypeScript + Vite frontend (`/frontend`), built with the **Option 04 — Tactile Clinical Bento** design system (`design-contract.md` and `DESIGN.md`).

---

## 1. Tech Stack & Design System

- **Framework & Build:** React `18.3.1`, TypeScript `5.7.2`, Vite `6.0.7` (`@vitejs/plugin-basic-ssl` HTTPS dev server on `:5173`), `react-router-dom` `7.1.1`, `lucide-react` `0.469.0`.
- **Vision & Transport Services:** `@mediapipe/tasks-vision` `1.4.0` inside `mediapipe.worker.ts`, native `RTCPeerConnection` + `RTCDataChannel`, WebSocket signaling & inference (`'MED4'` / `'MED5'` binary + JSON), and browser Web Speech API (`en-IN` STT & `speechSynthesis` TTS).
- **Theme & Color Tokens (`frontend/src/styles/tokens.css`):**
  - Bright clinical light theme adapted from **Sanzo Wada `SW-281`**: `--ground: #F5F8FA`, `--surface-1: #FFFFFF`, `--surface-2: #EAF1F5`, `--ink-primary: #0F172A` (`17.85:1` on cards), `--accent-primary: #005770` (`8.09:1` with white label), `--accent-secondary: #006B64`, `--status-warning-ink: #92400E` on `#FEF3C7`, `--status-danger-ink: #B91C1C` on `#FEF2F2`.
  - Dedicated WCAG AAA Live Caption surface: `--caption-bg: #0B1220` with `--caption-fg: #FFFFFF` (`18.72:1`) and `--caption-interim: #FDE047` (`14.20:1`).
- **Typography:** `Space Grotesk` (display headings), `Inter` (UI & body, `>= 16px` base), `JetBrains Mono` (`tabular-nums` for room IDs, FPS, timestamps, and latency ms).
- **Accessibility & Touch Targets (`frontend/src/styles/components.css`):**
  - All standalone buttons, toggles, segmented controls, and inputs enforce `min-height: 44px` (`48px` for primary `lg` call/record buttons), `16px` input font size, `3px` `:focus-visible` outline, `@media (hover: hover)`, and `@media (prefers-reduced-motion: reduce)`.
  - Zero hardcoded hex/rgb literals inside page or component files.

---

## 2. Reusable UI Primitives (`frontend/src/components/ui/`)

| Component | File | Purpose & States |
| :--- | :--- | :--- |
| **`AppShell`** | `ui/AppShell.tsx` | Shared sticky header: `MED-04` brand, `roleLabel` badge (`Patient`, `Doctor`, `Recorder`, `Room Setup`), `roomId` pill, connection `StatusChip`, privacy line (`"Video goes directly between you and your doctor"`), and `headerActions`. |
| **`Button`** | `ui/Button.tsx` | Variants: `primary`, `secondary`, `warning`, `danger`, `ghost`. Sizes: `md` (`44px`) and `lg` (`48px`). Supports `loading` spinner, `icon`, `aria-pressed`, and `:active` press feedback. |
| **`Card`** | `ui/Card.tsx` | 2D bento container (`16px` outer radius) with `padding` (`md`/`lg`), `spotlight` hover/focus border, `state` (`default`/`error`/`empty`/`selected`), `title`, `subtitle`, and `actions`. |
| **`StatusChip`** | `ui/StatusChip.tsx` | Pill indicator pairing an SVG icon with text (`connected`, `connecting`, `reconnecting`, `warning`, `error`, `neutral`) — never conveys state by color alone. |
| **`Badge`** | `ui/Badge.tsx` | Compact inline badge (`info`, `success`, `warning`, `danger`, `neutral`) with optional icon. |
| **`VideoTile`** | `ui/VideoTile.tsx` | `4:3` aspect-ratio video container handling 5 visual states (`ready`, `loading`, `empty`, `error`, `permission_denied`) with retry action, top/bottom overlays, and optional `framingGuide` dashed box (`"Keep shoulders and both hands inside this frame"`). |
| **`Modal`** | `ui/Modal.tsx` | Accessible dialog (`role="dialog"`, `aria-modal="true"`) with `Escape` key & backdrop close and `Close` button. |
| **`Toast`** | `ui/Toast.tsx` | `aria-live="polite"` status banner (`info`, `success`, `warning`, `error`, `neutral`) with optional `Dismiss` button. |
| **`FormControls`** | `ui/FormControls.tsx` | `InputField` (visible label, hint, `aria-describedby` error), `SelectField`, `CheckboxField`, and `SegmentedControl` (roving/pressed button group). |

---

## 3. Route-by-Route Inventory: Screens, Buttons & Displayed Content

### 3.1 Landing / Room Entry (`/` — `frontend/src/App.tsx`)

**What it displays:**
- `AppShell` header with `Room Setup` badge and `"Waiting to join"` status chip.
- Centered `"Start a Telehealth Consultation"` card with `Consultation Room Name` input (defaults to `room-01`, validates non-empty input with inline error).
- Help disclosure modal (`"Connecting on Two Devices & HTTPS Certificate Help"`) with 3-step LAN certificate instructions (`Advanced` -> `Proceed`).

**Buttons on `/`:**
| Button Label | Action / Effect |
| :--- | :--- |
| **`Join as Patient`** (`lg`, primary) | Validates room name and navigates to `/patient?room=<roomId>`. |
| **`Join as Doctor`** (`lg`, secondary) | Validates room name and navigates to `/doctor?room=<roomId>`. |
| **`Open Sign & Expression Recorder`** (ghost) | Navigates to `/record`. |
| **`Second-Laptop Setup`** (ghost) | Opens the HTTPS certificate & LAN setup modal. |
| **`Got it`** (inside modal) | Closes the setup modal. |

---

### 3.2 Patient Station (`/patient?room=<roomId>` — `Patient.tsx`, `PatientCamera.tsx`, `CaptionPanel.tsx`, `SignPlayback.tsx`, `VideoCall.tsx`)

**What it displays:**
1. **Header (`AppShell`):** `MED-04`, `Patient` badge, `Room <id>`, connection chip (`"Translation ready"` / `"Connecting..."` / `"Reconnecting"`), and privacy notice.
2. **Doctor Live Captions (`CaptionPanel.tsx`):**
   - High-contrast `#0B1220` caption box (`aria-live="polite"`).
   - Shows `"Waiting for your doctor to speak…"` when idle, finalized doctor speech in bold white (`#FFFFFF`), and live interim speech in underlined bright yellow (`#FDE047`).
   - Displays `"Delay: <N> ms"` badge once doctor captions arrive.
3. **Doctor Notices & Sent Phrase Card (`Patient.tsx`):**
   - `Toast` banner when doctor sends feedback (`"Doctor confirmed your message."` or `"Doctor asked you to repeat your last sign."`).
   - `"Sent to Doctor"` card showing the reconstructed clinical sentence sent from your signing, with `"Confirmed"` / `"Needs doctor review"` / `"Unclear — please repeat"` badge and `Delay: <N> ms`.
4. **ISL Sign Output (`SignPlayback.tsx`):**
   - Plays local `.mp4` ISL phrase videos when available, or renders a 2D skeletal **Digital ISL Avatar** `<canvas>` plus active gloss step badges (`ACTIVE` highlight).
5. **Video Consultation & Self-View (`VideoCall.tsx` + `PatientCamera.tsx`):**
   - **`"You (Patient)"` tile:** Mirrored local webcam with optional skeletal hand/pose `<canvas>` overlay, dashed framing box (`"Keep shoulders and both hands inside this frame"`), FPS badge (`<N> FPS`), and status badge (`"Your signing is being understood"` when ready, `"Getting ready"` while initializing). *(Note: `DEFAULT_INCLUDE_FACE` is `false` — no face landmarks or calibration bar are shown unless `VITE_INCLUDE_FACE=true`.)*
   - **`"Doctor"` tile:** Remote WebRTC video stream (or `"Waiting for the doctor to join room..."` / permission / connection error state).
6. **Call Health & Direct Notes (`VideoCall.tsx`):** Room signaling status, WebRTC video state, DataChannel badge, round-trip ping readout (`Ping: <N> ms`), and fallback text chat log.

**Buttons on `/patient`:**
| Button Label | Location | Action / Effect |
| :--- | :--- | :--- |
| **`Change Room`** | Header | Navigates back to `/`. |
| **`24px`** / **`30px`** / **`36px`** | `CaptionPanel` | Resizes live caption text (`aria-pressed`). |
| **`Hide guide`** / **`Show guide`** | `PatientCamera` tile | Toggles the hand/pose overlay on your self-view (`aria-pressed`). |
| **`Recalibrate`** *(only if `VITE_INCLUDE_FACE=true`)* | `PatientCamera` bottom bar | Restarts 45-frame neutral-face baseline capture. |
| **`Connection Help`** | `Video Consultation` header | Opens the troubleshooting modal (camera/mic permissions & HTTPS cert guide). |
| **`Mute Mic`** / **`Unmute Mic`** (`lg`) | Call control bar | Toggles local microphone audio track (`aria-pressed`). |
| **`Camera On`** / **`Camera Off`** (`lg`) | Call control bar | Toggles local camera video track (`aria-pressed`). |
| **`Reconnect Call`** *(when error)* | Call control bar / VideoTile | Restarts WebRTC + camera session (`Retry` in VideoTile). |
| **`End Call`** (`lg`, danger) | Call control bar | Leaves the room and returns to `/`. |
| **`Test Ping`** | `Call Health & Direct Notes` | Sends DataChannel/WS ping to measure RTT (`ms`). |
| **`Send`** | `Call Health & Direct Notes` | Sends a short text note to the Doctor over DataChannel/WS. |

---

### 3.3 Doctor Console (`/doctor?room=<roomId>` — `Doctor.tsx`, `DoctorPanel.tsx`, `LatencyOverlay.tsx`, `VideoCall.tsx`)

**What it displays:**
1. **Header (`AppShell`):** `MED-04`, `Doctor` badge, `Room <id>`, connection chip (`"Translation ready"` / `"Connecting..."` / `"Reconnecting"`).
2. **Hero Patient Video (`VideoCall.tsx`):**
   - Full-width `"Patient"` video tile as the hero focal element.
   - `"You (Doctor)"` self-view sits as a bottom-right Picture-in-Picture (`132–220px`) when live on desktop/tablet, and stacks cleanly below on mobile (`<= 640px`) or while waiting so it never overlaps placeholder text.
3. **Patient Said (`DoctorPanel.tsx`):**
   - Live partial gloss chain (`"Signing now: I → HOSPITAL"`) while the patient is mid-phrase.
   - Latest reconstructed clinical English card with timestamp, status badge (`"Confirmed"`, `"Needs review"`, `"Please confirm"`), `"Confidence: <N>%"`, `"Delay: <N> ms"`, and raw `Signs: [...]`.
   - Safety confirmation card (amber warning style) whenever `confidence < 0.45`, `status === 'needs_confirmation' | 'unknown'`, or uncertain expression cues are present.
   - Scroll-safe `"Earlier Phrases"` timestamped history list (up to 6 recent entries).
   - *(Optional expression support if enabled: human-readable badges `Question`, `Negation`, `Emphasis`, `Affirmation`, plus `"Facial expressions are not being read right now"` when `face_quality === 'unavailable'`.)*
4. **Your Speech to Patient Captions (`DoctorPanel.tsx`):**
   - Mic status chip (`"Listening"`, `"Mic idle"`, `"Speech unsupported"`).
   - Live transcript box (`aria-live="polite"`) showing exactly what is being sent to `/patient`.
   - Browser compatibility warning if Web Speech API is unavailable (non-Chrome browsers).
5. **Timing Breakdown (`LatencyOverlay.tsx`):**
   - Toggleable drawer (`[L]` key or `"Timing [L]"` button) showing clock offset (`ms`) and Last / Mean / P95 ms across 8 stages (`Capture → MP`, `MP → WS Send`, `WS Up`, `Model Inference`, `Clinical + Gate`, `WS Down`, `Doctor → TTS`, `Total P2D`).

**Buttons on `/doctor`:**
| Button Label | Location | Action / Effect |
| :--- | :--- | :--- |
| **`Timing [L]`** | Header | Opens/closes the `LatencyOverlay` timing drawer. |
| **`Change Room`** | Header | Navigates back to `/`. |
| **`Voice Readout On`** / **`Voice Muted`** | `Patient Said` card | Toggles automatic `en-IN` `speechSynthesis` readout (`aria-pressed`). |
| **`Confirm`** *(when confirmation needed)* | `Patient Said` card | Confirms uncertain phrase, notifies patient, and speaks it aloud via TTS. |
| **`Ask patient to repeat`** / **`Repeat requested`** | `Patient Said` card | Sends `repeat_requested` notice to `/patient`. |
| **`Start Live Captions`** / **`Stop Live Captions`** (`lg`) | `Your Speech to Patient Captions` | Starts/stops `en-IN` Web Speech API streaming STT. |
| **`Close [L]`** | `LatencyOverlay` | Closes the timing drawer. |
| **`Connection Help`**, **`Mute Mic`**, **`Camera On`**, **`End Call`**, **`Test Ping`**, **`Send`** | `VideoCall` | Same shared call controls as `/patient`. |

---

### 3.4 Clip Recorder (`/record` — `frontend/src/pages/Record.tsx`)

**What it displays:**
- `AppShell` header (`Recorder` badge, `"Recorder ready"` / `"Loading tracker"` chip).
- `"Camera & Signing Frame"` `VideoTile` with framing box, `"Tracking ready"` badge, and current state badge (`State: idle` / `calibrating` / `countdown` / `recording` / `saving`).
- 4-step workflow cards:
  1. **Step 1 — Signer & Mode:** Mode switcher (`NMM Phrase Mode` vs `Single Sign Mode`) and `Signer ID` input (e.g., `signerA`).
  2. **Step 2 — Phrase & Expression Type (or Sign Label):** Clinical phrase selector or sign label dropdown (showing saved clip counts per label), plus expression condition selector (`statement`, `yn_question`, `wh_question`, `negation`) with gesture guidance.
  3. **Step 3 — Baseline & Signer Consent *(NMM Phrase Mode)*:** Neutral baseline status (`"Captured (45 frames)"` / `"Not captured"`) and required consent checkbox (`"I consent to saving my numeric body and facial expression measurements..."`).
  4. **Step 4 — Record & Saved Clips:** `TA-09` `tabular-nums` status readout (countdown `3 → 2 → 1`, captured frame count) and saved clip count badges.

**Buttons on `/record`:**
| Button Label | Action / Effect |
| :--- | :--- |
| **`Back to Home`** | Navigates to `/`. |
| **`NMM Phrase Mode`** / **`Single Sign Mode`** (`SegmentedControl`) | Switches between 4-condition phrase recording and 30-frame isolated sign recording. |
| **`Capture 3s Neutral Baseline`** *(NMM mode)* | Captures 45 neutral frames (`mean`/`std`) before recording. |
| **`Start Recording (up to 6s)`** (`lg`, *NMM mode*) | Enabled once consent is checked; runs 1s countdown then records up to 90 frames (`POST /dataset/save_nmm`). |
| **`Stop & Save Clip`** (`lg`, danger, *NMM mode*) | Stops active recording early and saves `.npy` + `.json`. |
| **`Record 2s Clip (30 frames)`** (`lg`, *Single Sign mode*) | Runs 1s countdown then records 30 frames (`POST /dataset/save_sample`). |
| **`Refresh Counts`** | Re-fetches `/dataset/stats` and `/dataset/nmm_stats`. |

---

## 4. Background Services & Worker Pipeline (`frontend/src/services/`, `frontend/src/workers/`)

| Module | Responsibility |
| :--- | :--- |
| `services/webrtc.ts` | Manages `RTCPeerConnection`, Google STUN ICE gathering, `getUserMedia`, and ordered `RTCDataChannel` (`"events"`). |
| `services/signaling.ts` | Room WebSocket (`/ws/signaling/{room_id}`) for peer presence, SDP offer/answer, and ICE candidates. |
| `workers/mediapipe.worker.ts` & `services/mediapipe.ts` | Extracts 144-dim torso-normalized hands + upper-body pose features at `640×480` / `15 FPS` using `delegate: "GPU"` (`ImageBitmap` transfer, frame-skipping when busy, automatic main-thread fallback). |
| `services/inferenceWs.ts` | Persistent `/ws/inference/{room_id}` WebSocket client packing `'MED4'` binary `Float32Array` frames (`620 B`), running 10-sample NTP clock sync, and relaying `isl_prediction` / `doctor_caption` / `prediction_feedback`. |
| `services/speech.ts` | `DoctorSpeechRecognizer` (`en-IN` Web Speech API, `continuous: true`, `interimResults: true`) and `speakClinicalText` / `prewarmSpeechSynthesis` (`en-IN` TTS). |
