# MED-04 — Change Context

**Project:** MED-04: Bidirectional Indian Sign Language (ISL) Telehealth Bridge
**Last updated:** 2026-12-19
**Scope of this document:** every change made across the recent work sessions, what each change does and why, plus the model retraining performed on the newly recorded data.

---

## 1. Summary of Changes

| # | Area | File | Change |
|---|------|------|--------|
| 1 | Sentence builder | `backend/clinical.py` | Never drop a recognised sign; render body-location complaints |
| 2 | Streaming inference | `backend/inference_ws.py` | Reconstruct the sentence from the **whole** running gloss sequence |
| 3 | Recognizer docs | `backend/recognition.py` | Docstring aligned to whole-sequence reconstruction |
| 4 | Tests | `backend/test_isl_pipeline.py` | New regression test for multi-sign reconstruction |
| 5 | TTS trigger | `frontend/src/pages/Doctor.tsx` | Always speak the latest full sentence |
| 6 | TTS helper | `frontend/src/services/speech.ts` | Simplified signature; cancel previous utterance |
| 7 | Model vocab | `backend/models/label_map_custom.json` | 28 → **33** classes |
| 8 | Model checkpoint | `backend/models/isl_custom_gru.pt` | Retrained on 182 new user clips |
| 9 | Sentence grammar | `backend/clinical.py` | Grammatical English from glosses (greetings, implied subject, copula/age agreement) — raw `"Patient signed: …"` fallback eliminated |
| 10 | Recognition scope | `backend/recognition.py`, `backend/config.py`, `backend/inference_ws.py` | Inference allowlist — only locally-recorded + core clinical signs can be emitted |
| 11 | New sign | `backend/data/clinical/HELLO/`, `backend/models/*` | Added `HELLO` recordings; retrained to **34** classes; wired allowlist + sentence |
| 12 | Removed sign | `backend/data/clinical/YES/`, `backend/recognition.py`, `backend/clinical.py`, `frontend/src/pages/Record.tsx` | Removed `YES` recordings; retrained to **33** classes; dropped from allowlist/targets/sentence map |

---

## 2. Problem Being Solved

The system correctly recognised a multi-sign sequence (e.g. `I · HEAD · PAIN`) but the
constructed sentence was truncated to **"I am."** — content signs like `HEAD` and `PAIN`
were silently dropped.

Requirements that drove the fix:
- The reconstructed sentence must use **every** recognised gloss and form a meaningful
  clinical English sentence.
- No recognised sign may ever be silently discarded; if a mapping is impossible, fall back
  to listing the raw signs.
- Existing WebRTC / WebSocket infrastructure must not be broken.
- Low-confidence predictions (<0.45) must remain flagged for human confirmation.

---

## 3. Detailed Changes

### 3.1 `backend/clinical.py` — clinical sentence reconstruction

The root cause was the generic path in `reconstruct_clinical_english()`: for
`["I","HEAD","PAIN"]` it only built `subject="I" + copula="am"` with no predicate, yielding
`"I am."`.

New vocabulary sets:

```python
BODY_PARTS = {
    "HEAD", "FACE", "EYE", "EYES", "EAR", "EARS", "NOSE", "MOUTH", "TOOTH",
    "TEETH", "TONGUE", "THROAT", "NECK", "SHOULDER", "ARM", "ELBOW", "WRIST",
    "HAND", "FINGER", "CHEST", "STOMACH", "BACK", "HEART", "KNEE", "LEG",
    "ANKLE", "FOOT", "SKIN", "BONE",
}
SYMPTOM_NOUNS = {"PAIN", "FEVER", "COUGH", "COLD", "INJURY", "WOUND"}
# Countable symptoms take an article ("I have a cold."); uncountable ones don't.
_COUNTABLE_SYMPTOMS = {"COLD", "FEVER", "COUGH", "INJURY", "WOUND"}
# Nouns that can head a possessive subject phrase, e.g. "My friend is sick.".
PERSON_NOUNS = FAMILY_NOUNS | {"FRIEND"}
_SURFACE_ALIASES = {"THANKYOU": "thank"}
```

New helper functions:

- `_subject_possessive(subject)` — returns the possessive determiner that agrees with the
  subject (`I → my`, `My mother → her`, `My father → his`, …).
- `_symptom_noun(symptom)` — adds an article to countable symptom nouns so the phrase reads
  naturally (`COLD → "a cold"`, `PAIN → "pain"`).
- `_render_complaint(subject, body_parts, symptoms, is_past)` — renders a body-location
  complaint so every sign is used, e.g. `I` + `[head]` + `[pain]` →
  `"I have pain in my head."`. Returns `""` when there is no symptom.
- `_missing_glosses(cleaned, statement)` — lists content glosses whose surface form is
  absent from the rendered sentence (used by the safety net).

Behaviour changes inside `reconstruct_clinical_english()`:

1. **Generic-branch block** (when the fixed-phrase renderer returns nothing):
   collects `BODY_PARTS` / `SYMPTOM_NOUNS` and calls `_render_complaint`; if there are only
   body parts, it emits `"<Possessive> <parts>."` (e.g. `["I","HEAD"]` → `"My head."`).
2. **Copula branch** — only joins `subject + copula + predicate + time` when a predicate or
   time phrase exists. Otherwise it keeps the subject alone instead of a bare `"I am."`.
3. **Safety net** — after rendering, if any content gloss is missing from the sentence, it
   falls back to `"Patient signed: <raw glosses>."` rather than dropping a sign.

**Grammar improvements (2026-12-19 follow-up):** the generic branch was reworked so a bare
predicate or single content sign forms a **grammatical English sentence** instead of a raw
gloss dump. New behaviours:

- **Greetings detach into their own sentence** — `HOWAREYOU → "How are you?"`;
  `GOOD` + one part-of-day → `"Good morning."` (only when the rest is filler
  `I`/`YOU`/the part-of-day). Any residual signs are appended.
- **Implied first-person subject** — ISL frequently drops the subject, so a bare predicate
  now defaults to `I` (`SICK → "I am sick."`, `HOSPITAL → "I am at the hospital."`).
- **`PERSON_NOUNS`** (family + `FRIEND`) head a possessive subject —
  `FRIEND` + `SICK → "My friend is sick."`, `FRIEND HOSPITAL → "My friend is at the hospital."`.
- **Copula agreement** — `I → am`, `You/We/They → are`, else `is`; past `was/were`;
  duration `have/has been`.
- **Age as modifier vs predicate** — an `OLD` sign modifies an accompanying noun
  (`MOTHER OLD SICK BED → "My old mother is sick in bed."`) but stands alone as a predicate
  when no noun is present (`OLD → "I am old."`).
- **Time-only rendering** — a lone time sign renders as the time phrase
  (`TODAY → "Today."`, `MONDAY → "On Monday."`, `EVENING → "In the evening."`) instead of an
  incoherent `"I am today."`.
- **Countable-symptom articles** — `COLD → "I have a cold."`, `BABY COLD → "My baby has a cold."`.
- **`MEDICINE` subject** — `I` + `MEDICINE` (no state adjective) → `"My medicine is …"`.

Verified outputs:

| Input glosses | Output |
|---|---|
| `I HEAD PAIN` | `I have pain in my head.` |
| `I STOMACH PAIN` | `I have pain in my stomach.` |
| `I CHEST PAIN` | `I have pain in my chest.` |
| `I HEAD PAIN FEVER` | `I have pain and fever in my head.` |
| `MOTHER HEAD PAIN` | `My mother has pain in her head.` |
| `BABY HEAD PAIN` | `My baby has pain in their head.` |
| `I HEAD` | `My head.` |
| `I SICK TODAY` | `I am sick today.` (unchanged) |
| `SICK` | `I am sick.` |
| `HOSPITAL` | `I am at the hospital.` |
| `GOOD MORNING` | `Good morning.` |
| `HOWAREYOU` / `YOU HOWAREYOU` | `How are you?` |
| `FRIEND SICK` | `My friend is sick.` |
| `FRIEND HOSPITAL` | `My friend is at the hospital.` |
| `COLD` / `I COLD` / `BABY COLD` | `I have a cold.` / `I have a cold.` / `My baby has a cold.` |
| `OLD` / `I OLD` | `I am old.` / `I am old.` |
| `MOTHER OLD SICK BED` | `My old mother is sick in bed.` |
| `TODAY` / `MONDAY` / `EVENING` | `Today.` / `On Monday.` / `In the evening.` |
| `CHILD SICK YESTERDAY EVENING` | `My child was sick yesterday evening.` |

Diagnostic over all **33 custom glosses + representative combos**: **0** raw
`"Patient signed: …"` fallbacks remain.

### 3.2 `backend/inference_ws.py` — streaming reconstruction

Previously the room tracked `last_spoken_count` and spoke only the **newest** sign(s),
which combined with the builder bug to drop content.

- Removed the `last_spoken_count` field from `InferenceRoom`.
- On `phrase_ready`, the sentence is now rebuilt from the **whole** running sequence
  (`rec.phrase_glosses`), so every sign is used. `phrase_ready` fires once per new sign, so
  a growing phrase is never repeated aloud:

```python
if rec.state == "phrase_ready" and rec.phrase_glosses:
    sentence = reconstruct_clinical_english(rec.phrase_glosses)
    if not sentence:
        continue
    gated = gate_prediction(rec.confidence, sentence)
    ...
```

- The `reset_recognizer` handler now resets `room.last_broadcast_glosses = []`.

### 3.3 `backend/recognition.py` — documentation only

`_emit_sign` docstring updated to state that the full running sequence is surfaced via
`phrase_glosses` and that consumers reconstruct from the whole sequence (no logic change).

### 3.4 `backend/test_isl_pipeline.py` — regression test

Added `test_multi_sign_reconstruction_uses_every_gloss()`:

- Asserts `("I","HEAD","PAIN") → "I have pain in my head."`, and the same for
  `STOMACH` / `CHEST`, and `("MOTHER","HEAD","PAIN") → "My mother has pain in her head."`
- Asserts each content gloss appears in the output (i.e. none dropped).
- Regression guard: `["I","HEAD","PAIN"] != "I am."`

### 3.5 `frontend/src/pages/Doctor.tsx` — auto-TTS trigger

The `speakClinicalText(msg.sentence, cb, false)` call dropped the third argument so the
default (cancel-then-speak) behaviour applies — each refined full sentence replaces the
previous one instead of queueing fragments.

### 3.6 `frontend/src/services/speech.ts` — TTS helper

Signature simplified (removed the now-unused `interrupt` parameter) and it always cancels
the previous utterance before speaking the latest complete sentence:

```typescript
export function speakClinicalText(text: string, onStart?: (ts: number) => void): void {
  if (!('speechSynthesis' in window) || !text.trim()) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  ...
}
```

### 3.7 `backend/models/label_map_custom.json` — vocabulary

Grew from **28 → 33** classes after retraining. Newly added labels:

`COLD`, `FRIEND`, `HAPPY`, `HOWAREYOU`, `YOU`

| Property | Value |
|---|---|
| `feature_dim` | 144 |
| `seq_len` | 24 |
| `rejection_threshold` | 0.45 |

### 3.8 Recognition allowlist — only locally-recorded signs

The user asked that the system **only recognise the signs they recorded themselves**, so no
unrelated INCLUDE-only class (e.g. `CAT`, `BABY`, `GOOD`) is ever emitted. This is enforced
with an **inference-time probability mask** (no retraining — the 33-class checkpoint is
untouched).

- `backend/recognition.py`:
  - New `RECORDED_SIGNS` (`CHEST, COLD, FAMILY, FRIEND, HAPPY, HEAD, HELLO, HOWAREYOU, I,
    PAIN, SICK, STOMACH, TODAY, YOU`) and `RECOGNITION_ALLOWLIST = RECORDED_SIGNS ∪ ISL_TARGET_SIGNS`.
  - `ContinuousISLRecognizer` gains an `allowed_glosses` parameter (defaults to the allowlist
    when the toggle is on) and builds a 0/1 `_allowed_mask` over the vocab.
  - In `infer_window()`, `probs` is multiplied by the mask **before** smoothing/argmax, so the
    best allowed sign wins; `NO_SIGN` is always allowed. Confidence is the model's raw
    probability for the chosen sign (not renormalised), keeping the emit gate conservative.
- `backend/config.py`: `ENFORCE_RECOGNITION_ALLOWLIST = True` — set to `False` to allow the
  full vocabulary again.
- `backend/inference_ws.py`: `/api/isl_status` now reports `allowlist_active` and
  `allowed_signs`.

**Effective allowlist** (intersected with the 33-class checkpoint): 14 recorded signs
(incl. `HELLO`) + `DOCTOR`, `MEDICINE`, `THANKYOU` = **17** emittable signs (+ `NO_SIGN`).
Note `NO`, `HELP`, `WATER`, `FOOD`, `FEVER` are not in the trained checkpoint, so they cannot
be recognised (the allowlist lists them but the model has no such class). `YES` was removed
from the allowlist and the model entirely (see §4.2).

Blocked classes (15): `ALRIGHT, BABY, BED, CHILD, EVENING, FATHER, GOOD, HEALTHY, HOSPITAL,
MONDAY, MORNING, MOTHER, NIGHT, OLD, YESTERDAY`.

Verified: 200 random windows → **0** leaks into blocked classes.

---

## 4. Model Retraining (2026-12-19)

New recorded frame data was added under `backend/data/clinical/`. The trainer
`backend/train_isl_custom.py` (144-dim, `ClinicalGRUModel`, Apple-Silicon MPS) merged these
clips with the INCLUDE clinical 144-dim features and NO_SIGN rest frames.

**Clips per label (user recordings, 182 total):**

| Label | Clips | Label | Clips |
|---|---|---|---|
| CHEST | 1 | HOWAREYOU | 11 |
| COLD | 11 | I | 31 |
| FAMILY | 13 | PAIN | 28 |
| FRIEND | 10 | SICK | 6 |
| HAPPY | 13 | STOMACH | 1 |
| HEAD | 31 | TODAY | 10 |
| YES | 4 | YOU | 12 |

**Exact command:**

```bash
backend/.venv/bin/python backend/train_isl_custom.py --data-dir backend/data/clinical --epochs 120
```

**Actual results:**

- Classes: **33** (was 28)
- Train / val: 774 / 102 (merged with INCLUDE + NO_SIGN rest frames)
- **Held-out Top-1 = 97.06% | Top-3 = 97.06% | mean top-1 confidence = 0.979**
- Saved checkpoint → `backend/models/isl_custom_gru.pt`
- Saved label map → `backend/models/label_map_custom.json`

**Backups created before overwriting:**

- `backend/models/isl_custom_gru.pt.bak_20261219_062131`
- `backend/models/label_map_custom.json.bak_20261219_062131`

**Caveats:**

- The `stratified` split is **not** signer-disjoint, so the 97.06% figure is
  **provisional**. Use `--split-mode signer` for a trustworthy number.
- `CHEST` and `STOMACH` have only 1 clip each (trainer flags them as overfit-risk).
- The new conversational glosses `FRIEND`, `HAPPY`, `HOWAREYOU`, `YOU` and `COLD` are all
  now mapped to grammatical English by the sentence builder (see §3.1) — none fall back to
  the raw `"Patient signed: …"` form.
- No backend restart is required: the recognizer is built per WebSocket connection, so new
  sessions pick up the new checkpoint automatically.

### 4.1 `HELLO` sign added (retrain 2026-12-19)

The user recorded a `HELLO` sign (`backend/data/clinical/HELLO/`, 9 clips). Since the trainer
auto-discovers folders, `HELLO` became a new class; it also has 21 INCLUDE clips, so the
merged training set is well-populated.

**Exact command:**

```bash
backend/.venv/bin/python backend/train_isl_custom.py --data-dir backend/data/clinical --epochs 120
```

**Actual results:**

- Classes: **34** (added `HELLO`)
- Train / val: 800 / 106
- **Held-out Top-1 = 94.34% | Top-3 = 97.17% | mean top-1 conf = 0.979** (PROVISIONAL)
- `HELLO` also added to `RECORDED_SIGNS` (recognition allowlist) and to
  `BASIC_ISL_SENTENCES` → `"Hello."`, plus a greeting branch so `HELLO I SICK` →
  `"Hello. I am sick."`
- Backups created before overwriting:
  `backend/models/isl_custom_gru.pt.bak_20261219_070439`,
  `backend/models/label_map_custom.json.bak_20261219_070439`

**Verification:** 8/9 of the recorded `HELLO` clips are classified as `HELLO`; the class is in
the live model vocab and passes the allowlist.

### 4.2 `YES` sign removed (retrain 2026-12-19)

At the user's request, the `YES` sign was removed so the model neither recognises nor speaks
it. `YES` was a user-only class (INCLUDE has no `YES`), so deleting the recordings drops it
entirely.

Changes:

- Deleted `backend/data/clinical/YES/*.npy` (4 clips).
- Removed `YES` from `RECORDED_SIGNS` and `ISL_TARGET_SIGNS` in `backend/recognition.py`.
- Removed `"YES": "Yes."` from `BASIC_ISL_SENTENCES` in `backend/clinical.py`.
- Removed `'YES'` from `ISL_TARGET_LABELS` in `frontend/src/pages/Record.tsx` (recording UI).
- Updated `backend/test_isl_pipeline.py` (basic-sign map now 10 signs).

**Exact command:**

```bash
backend/.venv/bin/python backend/train_isl_custom.py --data-dir backend/data/clinical --epochs 120
```

**Actual results:**

- Classes: **33** (down from 34; `YES` gone)
- Train / val: 797 / 105
- **Held-out Top-1 = 95.24% | Top-3 = 96.19% | mean top-1 conf = 0.983** (PROVISIONAL)
- Backups: `backend/models/isl_custom_gru.pt.bak_20261219_071727`,
  `backend/models/label_map_custom.json.bak_20261219_071727`

**Verification:** `YES` is absent from the live vocab, the allowlist, and the label map;
`CLINICAL_GRAMMAR_AND_VOCAB_TESTS_OK`, `ISL_PIPELINE_TESTS_OK`, and
`STREAMING_RECOGNIZER_UNIT_TESTS_OK` all pass with `vocab=33`.

---

## 5. Verification Performed

| Check | Command | Result |
|---|---|---|
| Clinical grammar | `backend/.venv/bin/python backend/test_clinical.py` | `CLINICAL_GRAMMAR_AND_VOCAB_TESTS_OK` (12/12 + NMM fusion) |
| Streaming logic | `backend/.venv/bin/python backend/test_streaming.py` | `STREAMING_RECOGNIZER_UNIT_TESTS_OK` |
| Full pipeline | `backend/.venv/bin/python backend/test_isl_pipeline.py` | `ISL_PIPELINE_TESTS_OK` (vocab=33) |
| Grammar coverage | 33 glosses + combos diagnostic | 0 raw `"Patient signed: …"` fallbacks |
| Allowlist scope | 200 random windows → blocked-class leak check | 0 leaks; 17 emittable signs |
| HELLO sign | 9 recorded `HELLO` clips through the model | 8/9 classified as `HELLO` |
| YES removal | vocab / allowlist / label-map check | `YES` absent everywhere; `vocab=33` |
| TypeScript build | `cd frontend && npx tsc --noEmit` | clean (exit 0) |
| Live model status | `GET /api/isl_status` | `model=custom_isl, vocab_size=33` |

Note: `test_nmm_ws.py` fails at baseline (TimeoutError waiting for the `nmm_calibration`
ack) — pre-existing and unrelated to these changes.

---

## 6. Running the Application

**Backend (port 8000):**

```bash
backend/.venv/bin/uvicorn main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
```

**Frontend (port 5173, HTTPS via `@vitejs/plugin-basic-ssl`):**

```bash
cd frontend && npm run dev
```

**Session links (same Wi-Fi required):**

- Patient screen (this laptop): `https://localhost:5173/patient?room=room-01`
- Doctor screen (second laptop): `https://<macbook-ip>:5173/doctor?room=room-01`

Both screens must use the **same room id**. The self-signed certificate warning is expected —
click **Advanced → Proceed** on each machine. WebRTC `getUserMedia` requires HTTPS, which is
why the dev server is HTTPS-only.

---

## 7. Constraints & Conventions

- Landmark feature vector is exactly **144-dim** (126 hand + 18 pose). Legacy 152-dim clips
  are sliced to the first 144 dims for training.
- Normalization is identical frontend/backend (shoulder-mid based, scale floor 0.05).
- No LLMs in the real-time inference path.
- Confidence gating: HIGH ≥ 0.80 (auto-confirmed, TTS on); MEDIUM ≥ 0.45 (needs
  confirmation); below 0.45 → `unknown`, TTS off.
- Sentence reconstruction must include every recognised sign and render **grammatical
  English** (implied subject, copula/age agreement, articles), only falling back to raw sign
  listing when no mapping is possible.
- Recognised signs are restricted to an allowlist (recorded signs + core clinical) via
  `ENFORCE_RECOGNITION_ALLOWLIST`; anything else collapses to `NO_SIGN` instead of emitting an
  INCLUDE-only class.
- Model selection priority: custom ISL model → clinical-only 144 → INCLUDE 263 (144) →
  INCLUDE 263 (152).
