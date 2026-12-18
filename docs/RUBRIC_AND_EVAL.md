# MED-04 Rules, Disqualifiers & Evaluation Spec

## Hard Disqualifiers (NEVER Violate)
1. **No static A-Z fingerspelling demos** and **no pre-canned cheat buttons** that bypass live webcam keypoint recognition.
2. **Must be a live 2-machine WebRTC call** under room lighting (Patient on Machine 1, Doctor on Machine 2).
3. **No signer-dependent validation** (never train and test on the same signer).
4. **No test-set leakage** and **no precomputed lookup tables keyed to judge inputs**.

## 100-Point Judging Rubric
- **30 pts:** Continuous ISL Recognition & Gloss Accuracy (3-5 chained signs per phrase, transition segmentation, held-out INCLUDE + clinical accuracy).
- **25 pts:** Bidirectional WebRTC & Sub-Second Streaming (full-duplex stability, <=1.5s P2D, <=1.2s D2P, zero frame-drop lockups).
- **20 pts:** Clinical Grammar & Safety Confirmation (SOV-to-English reconstruction, confidence thresholding, safety UX).
- **15 pts:** Engineering Rigor & Benchmarks (reproducible eval pipeline, signer-independent hygiene, keypoint normalization ablations, fixed random seeds).
- **10 pts:** Telehealth Accessibility & Craft (high-contrast captions, legible sign playback, clean Doctor/Patient ergonomics).

## Mandatory `EVAL_REPORT.md` Sections
1. Track & team + Repo URL + exact frozen Git commit SHA.
2. Dataset & split hygiene (INCLUDE/INCLUDE-50, ISL-CSLTR, held-out clinical set, signer-independent split, fixed seeds).
3. Quantitative table: Held-out Top-1/Top-3 sign accuracy, Continuous WER & Gloss Error Rate across 15 multi-sign clinical phrases (3-5 signs each), P2D latency (<=1.5s), D2P latency (<=1.2s).
4. Ablation / failure analysis (e.g., keypoint normalization ablation + known failure modes).
5. Hardware & runtime notes (MacBook Air M5 16GB, peak RAM, cold-start & per-window latency).
6. Single reproducible eval command (e.g., `python evaluation/metrics.py --seed 42`).
