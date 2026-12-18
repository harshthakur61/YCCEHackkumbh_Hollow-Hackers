# NMM Signer Recording & Labeling Guide

## 1. Consent & Privacy
- Every recording session on `/record` requires checking the **explicit consent checkbox** before any features are saved to disk.
- **Only numeric landmarks, blendshapes, and head-pose angles `(T, 20)` are stored** under `backend/data/nmm/`—never raw webcam video or face images.

## 2. Target Phrases & Conditions
Record each of the **12 clinical phrases** in `assets/clinical_vocabulary.json` (`cp-01` .. `cp-12`) under **4 grammatical conditions**:

| Condition Key | Grammatical Meaning | Facial / Head NMM Tendency (to be verified with fluent ISL signer) |
| :--- | :--- | :--- |
| `statement` | Declarative baseline | Neutral brows, steady head, normal eye aperture |
| `yn_question` | Yes/No question (e.g., *"Are you sick today?"*) | Sustained brow raise (`browInnerUp` / `browOuterUp`), slight head forward / tilt |
| `wh_question` | Wh-question (e.g., *"When were you sick?"*) | Brow furrow / lowering (`browDownLeft/Right`), slight head tilt |
| `negation` | Negated statement (e.g., *"I am not sick today."*) | Horizontal head shake (yaw oscillation), optional brow lowering / frown |

*(Optional additional markers for auxiliary runs: `emphasis` with wide eyes / open jaw / stronger brow motion, and `affirmation` with vertical head nod.)*

## 3. Recording Protocol (Signer-Independent Hygiene)
1. **Signer ID:** Enter a unique signer identifier (e.g., `signerA`, `signerB`, `signerC`). Record at least **3 distinct signers** so train/dev/test splits never share a signer.
2. **Neutral Calibration First:** Before recording clips for a signer, run the 3-second *"Relax your face and look at the camera"* calibration so per-signer neutral baseline `mean` and `std` are stored in the clip metadata.
3. **Framing & Lighting:** Keep the full face and upper torso visible under even front lighting; avoid turning the head past `±35°` yaw or `±30°` pitch.
4. **Storage Layout:**
   - Features: `backend/data/nmm/{condition}/{signer_id}_{phrase_id}_{idx:04d}.npy` (`float32`, shape `(T, 20)`)
   - Metadata: `backend/data/nmm/{condition}/{signer_id}_{phrase_id}_{idx:04d}.json`
