# MED-04 Evaluation Report (`EVAL_REPORT.md`)

## 1. Track, Team & Repository
- **Track:** MED-04 — Bidirectional Indian Sign Language (ISL) Telehealth Bridge
- **Team:** Hollow-Hackers (YCCE HackKumbh)
- **Repository:** `https://github.com/harshthakur61/YCCEHackkumbh_Hollow-Hackers`
- **Frozen Commit SHA:** `<FREEZE_COMMIT_SHA>`

---

## 2. Dataset & Split Hygiene
- **Primary Dataset:** **AI4Bharat INCLUDE** ([Zenodo Record 4010759](https://zenodo.org/records/4010759), licensed under **CC BY-NC-SA 4.0**).
  - Extracted **4,284** `.MOV`/`.MP4` videos across **263** sign classes, plus **260** `NO_SIGN` rest/transition clips (`200` train-split, `60` test-split) = **264 total classes**.
  - Official AI4Bharat splits (`manifest_152.csv`): **3,121 train** / **347 dev (val)** / **816 test** (plus `175` train / `25` dev `NO_SIGN` clips).
  - **Signer-independence note:** INCLUDE filenames (`MVI_XXXX.MOV`) do not expose signer IDs; the official AI4Bharat `include_train.txt` / `include_val.txt` / `include_test.txt` splits were used verbatim.
- **Zero Leakage & Data Policy Compliance:**
  - All hyperparameter selection (`--hparam-search`) and checkpoint selection used the **dev (`val`) split only**. The `test` split was never used for tuning.
  - **Confirmed:** Zero judge/blind inputs and **none** of the developer's own `backend/data/clinical/` recordings were used in training, tuning, or evaluation.
- **Random Seeds:** Fixed `seed=42` across model initialization, augmentation, and sampling (with 5-seed evaluation across `42, 43, 44, 45, 46`).

---

## 3. Quantitative Results vs. Baseline

### 3.1 Official INCLUDE Test-Split Accuracy (`816` clips, 263 classes)
| Metric | Seed 42 | 5-Seed Mean ± Std (`42..46`) |
| :--- | :---: | :---: |
| **All Classes Top-1 (`816` clips)** | **73.04%** | `0.7304 ± 0.0000` |
| **All Classes Top-3 (`816` clips)** | **89.95%** | `0.8995 ± 0.0000` |
| **Clinical Subset Top-1 (`66` clips, 22 glosses)** | **66.67%** | `0.6667 ± 0.0000` |
| **Clinical Subset Top-3 (`66` clips, 22 glosses)** | **83.33%** | — |
| **`NO_SIGN` Transition Rejection (`60` test clips)** | **98.33%** | — |

### 3.2 Synthetic-Transition Continuous Benchmark (`12 / 12` INCLUDE-covered clinical phrases)
> [!NOTE]
> This is a **synthetic-transition continuous benchmark built from held-out dataset clips** (chaining INCLUDE `test`-split clips with 6-frame linear transitions and 12 rest frames through the live sliding-window `ContinuousISLRecognizer`), **not** live or real-signer continuous data. The live 2-laptop stage demo is the true continuous test.

- **Covered Phrases:** `12 / 12` phrases in [clinical_vocabulary.json](file:///Users/harsh_thakur/Desktop/MED%20-%2004/assets/clinical_vocabulary.json)
- **Continuous Gloss Error Rate (GER):** `62.22%` (5-seed: `0.6089 ± 0.0178`)
- **Continuous Word Error Rate (WER):** `64.63%`

### 3.3 Per-Stage Latency: Baseline (`baseline-pre-optimization`) vs. Optimized
Measured via `backend/test_latency.py` replaying 3-sign chains from held-out INCLUDE test clips at 15 FPS with NTP clock-offset sync (`~0.01 ms` on localhost):

| Stage | Baseline JSON Mean / P95 (ms) | Optimized Binary Mean / P95 (ms) | Change |
| :--- | :---: | :---: | :---: |
| **`ws_up` (Client → Server WS)** | `0.61` / `0.77` | **`0.37`** / **`0.48`** | **-39%** |
| **`model` (MPS GRU Window)** | `8.61` / `9.73` | **`5.17`** / **`6.45`** | **-40%** |
| **`clinical` (Segmentation Wait + Grammar)** | `3731.34` / `5470.04` | **`2829.58`** / **`3888.12`** | **-24%** |
| **`ws_down` (Server → Doctor WS)** | `0.42` / `0.53` | **`0.40`** / **`0.56`** | **-5%** |
| **`d2p_caption` (Doctor → Patient Relay)** | `0.50` / `0.86` | **`0.32`** / **`0.62`** | **-36%** |

- **Scripted 3-Sign Phrase Replay (`I SICK TODAY`):** End of final active sign frame to Doctor `isl_prediction` arrival = **`815.93 ms`** (within the `<= 1,500 ms` P2D budget).

---

### 3.4 Facial Non-Manual Marker (NMM) Evaluation (`--nmm`)
> [!NOTE]
> Positive webcam NMM clips (`backend/data/nmm/`) have **not** been collected yet; therefore per-class precision/recall/F1, confusion matrix, and rules-vs-learned comparison are explicitly marked **`not measured`**. All FP rates, latency overheads, and fusion outputs below are measured directly.

| NMM Metric / Ablation | Measured Value | Notes |
| :--- | :---: | :--- |
| **Positive NMM Classification (Precision / Recall / F1 / Confusion Matrix)** | **`not measured`** | `0` consented webcam clips (`0` signers) under `backend/data/nmm/` |
| **Rules vs. Learned Span Classifier (`train_nmm.py`)** | **`not measured`** | Requires `>= 12` clips across `>= 2` signers |
| **INCLUDE Neutral-Face FP (Uncalibrated Pop. Baseline, `n=399` test clips)** | **`21.55%` any / `12.03%` meaning** | Population stats from `14,221` train frames; uncalibrated outputs capped `<= 0.68` (`possible`, no auto-TTS) |
| **INCLUDE Neutral-Face FP (With First-10-Frame Mean Calibration, `n=397`)** | **`6.30%` any / `5.04%` strong** | **3.4x FP reduction** vs. uncalibrated baseline |
| **Ablation: No Head-Pose Features (`yaw/pitch/roll` masked, `n=397`)** | **`3.27%` any** | Removes residual head-motion FP on neutral isolated signs |
| **Deterministic Phrase + Safety Fusion (`5` cases)** | **`5 / 5` passed** | Statement, `yn_question`, `wh_question`, `negation`, & weak/`possible` confirmation holdout (`should_tts=False`) |
| **Scripted `/ws/inference` `'MED5'` Replay (`I SICK`)** | **`3 / 3` passed** | `"I am sick."` (`3 ms`), `"Am I sick?"` (`2 ms`), `"I am not sick."` (`3 ms`) |
| **NMM Per-Frame Overhead (`500` frames)** | **`0.0038 ms` mean (`0.0045 ms` p95)** | Span finalization over WS `'MED5'`: `0.313–0.748 ms` (`< 10 ms` budget) |

---

## 4. Ablation & Failure Analysis

### 4.1 Real-Run Ablations (Official INCLUDE Test Split)
| Ablation | Top-1 | Top-3 | Notes |
| :--- | :---: | :---: | :--- |
| **Baseline (Normalized, 152-dim w/ Face)** | **73.04%** | **89.95%** | Full feature vector |
| **Unnormalized Coordinates (Scale/Offset Drift)** | `39.46%` | `57.23%` | **-33.58%** Top-1 drop without torso normalization |
| **`--no-face` (`144`-dim Hands + Pose only)** | **75.25%** | **91.42%** | **+2.21%** Top-1 gain; lower browser compute |
| **`NO_SIGN` Transition Training** | `98.33%` rejection | — | Rejects 59/60 held-out rest/transition clips |
| **Old Pause-Based vs. Sliding-Window (`STRIDE=3`, `WINDOW=24`)** | — | — | Cuts `clinical` wait from `3,731 ms` to `2,830 ms` (`816 ms` sign-end-to-doctor) |

### 4.2 Known Failure Modes & Risks
1. **Domain Shift (Dataset vs. Live Webcam):** INCLUDE videos are recorded under controlled framing/lighting; live hackathon/clinic webcams have variable lighting, camera angles, and clothing contrast.
2. **Continuous Chaining Drop (`73.04%` isolated → `62.22%` GER):** Short, low-motion signs (e.g., `I`, `TODAY`) can dip below `MOTION_ACTIVE_THRESHOLD = 0.015` or miss `AGREE_N = 2` consecutive hits during synthetic transitions, causing omissions in chained phrases.
3. **Cross-Machine Browser Variance:** Live 2-laptop P2D/D2P latency depends on local Wi-Fi jitter and Web Speech API (`en-IN`) endpointing delay on the Doctor's browser.
4. **NMM Calibration, Occlusion & Signer Validation:** If hands briefly occlude the face or head yaw/pitch exceeds `±35°` / `±30°`, face quality gates to `unavailable` and suppresses NMM tags; furthermore, the configurable NMM rules (`yn_question` brow raise, `wh_question` brow furrow, `negation` head shake) await validation and potential retraining with fluent ISL signers.

---

## 5. Hardware & Runtime Notes
- **Host:** MacBook Air M5 (macOS), PyTorch `2.16.0` on **`mps`** device.
- **Cold Start (`ContinuousISLRecognizer` + warmup):** `205.32 ms`
- **Per-Window Inference (`(1, 24, 152)` on `mps`):** `5.17 ms` mean (`6.45 ms` p95)
- **Peak Process RAM:** `391.88 MB`

---

## 6. Single-Command Reproduction
```bash
backend/.venv/bin/python evaluation/metrics.py --seed 42 --nmm
```

---

## Citation
- Sridhar, A., Ganesan, R. G., Kumar, P., & Khapra, M. (2020). *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition*. ACM Multimedia (MM '20). Zenodo 4010759 (CC BY-NC-SA 4.0).
