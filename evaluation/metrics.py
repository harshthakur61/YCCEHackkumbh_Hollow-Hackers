"""Reproducible evaluation suite for MED-04 (official INCLUDE test split + ablations).

Strictly adheres to DATA POLICY:
- Evaluates ONLY on official AI4Bharat INCLUDE test split + test-only transitions.
- Never uses backend/data/clinical/ or synthetic phrases.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from clinical import reconstruct_clinical_english
from confidence import gate_prediction
from config import WINDOW
from nmm import (
    IDX_FACE_PRESENT,
    IDX_PITCH_DEG,
    IDX_ROLL_DEG,
    IDX_YAW_DEG,
    NmmDetector,
    NmmTag,
)
from recognition import (
    CLINICAL_MODEL_PATH,
    FEATURE_DIM,
    LABEL_MAP_PATH,
    ContinuousISLRecognizer,
    select_device,
    set_deterministic_seed,
)
from train_include import resample_sequence

INCLUDE_DIR = ROOT_DIR / "backend" / "data" / "include"
MODEL_144_PATH = BACKEND_DIR / "models" / "clinical_gru_144.pt"
LABEL_MAP_144_PATH = BACKEND_DIR / "models" / "label_map_144.json"


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def compute_error_rate(refs: list[list[str]], hyps: list[list[str]]) -> float:
    total = sum(len(r) for r in refs)
    if total == 0:
        return 0.0
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / total


def load_test_manifest(dim: int) -> dict[str, list[Path]]:
    manifest = INCLUDE_DIR / f"manifest_{dim}.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}. Run backend/prepare_include.py first.")
    by_label: dict[str, list[Path]] = {}
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"].strip().lower() == "test":
                lbl = row["label"].strip().upper()
                p = ROOT_DIR / row["npy_path"]
                if p.exists():
                    by_label.setdefault(lbl, []).append(p)
    return by_label


def eval_isolated_test(
    recognizer: ContinuousISLRecognizer,
    by_label: dict[str, list[Path]],
    clinical_glosses: set[str],
    simulate_unnormalized: bool = False,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    all_t1 = all_t3 = all_n = 0
    clin_t1 = clin_t3 = clin_n = 0
    latencies: list[float] = []

    for lbl, paths in sorted(by_label.items()):
        for p in paths:
            arr = np.load(p).astype(np.float32)
            win = resample_sequence(arr, recognizer.window_size)
            if simulate_unnormalized:
                win = win.copy()
                win[:, :144] = win[:, :144] * float(rng.uniform(0.55, 1.85)) + rng.uniform(-0.6, 0.6)

            _, _, lat_ms, top3 = recognizer.infer_window(win, apply_smoothing=False)
            latencies.append(lat_ms)
            top3_labels = [g for g, _ in top3]

            all_n += 1
            if top3_labels[0] == lbl:
                all_t1 += 1
            if lbl in top3_labels:
                all_t3 += 1

            if lbl in clinical_glosses:
                clin_n += 1
                if top3_labels[0] == lbl:
                    clin_t1 += 1
                if lbl in top3_labels:
                    clin_t3 += 1

    return {
        "all_count": all_n,
        "all_top1": round(all_t1 / max(1, all_n), 4),
        "all_top3": round(all_t3 / max(1, all_n), 4),
        "clinical_count": clin_n,
        "clinical_top1": round(clin_t1 / max(1, clin_n), 4),
        "clinical_top3": round(clin_t3 / max(1, clin_n), 4),
        "mean_window_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0,
        "p95_window_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
    }


def eval_continuous_synthetic_transitions(
    recognizer: ContinuousISLRecognizer,
    by_label: dict[str, list[Path]],
    seed: int = 42,
) -> dict[str, object]:
    """Synthetic-transition continuous benchmark built from held-out INCLUDE test clips."""
    phrases_path = ROOT_DIR / "evaluation" / "test_phrases.json"
    phrases = json.loads(phrases_path.read_text(encoding="utf-8"))["phrases"]
    rng = np.random.default_rng(seed)

    gloss_refs: list[list[str]] = []
    gloss_hyps: list[list[str]] = []
    word_refs: list[list[str]] = []
    word_hyps: list[list[str]] = []
    covered = 0

    for p in phrases:
        target_glosses: list[str] = p["glosses"]
        if not all(g in by_label and len(by_label[g]) > 0 for g in target_glosses):
            continue
        covered += 1
        recognizer.reset()

        clips = [np.load(by_label[g][int(rng.integers(0, len(by_label[g])))]).astype(np.float32) for g in target_glosses]
        ts = 1000
        dt = 66
        emitted_phrase: list[str] = []

        for j, clip in enumerate(clips):
            for row in clip:
                ts += dt
                out = recognizer.push_frame(row, ts)
                if out.state == "phrase_ready":
                    emitted_phrase.extend(out.phrase_glosses)
            if j < len(clips) - 1:
                end_a, start_b = clip[-1], clips[j + 1][0]
                for alpha in np.linspace(0.0, 1.0, 6, dtype=np.float32):
                    ts += dt
                    out = recognizer.push_frame((1.0 - alpha) * end_a + alpha * start_b, ts)
                    if out.state == "phrase_ready":
                        emitted_phrase.extend(out.phrase_glosses)

        rest = np.zeros((recognizer.input_dim,), dtype=np.float32)
        for _ in range(12):
            ts += dt
            out = recognizer.push_frame(rest, ts)
            if out.state == "phrase_ready":
                emitted_phrase.extend(out.phrase_glosses)

        if not emitted_phrase and recognizer.phrase_glosses:
            emitted_phrase = list(recognizer.phrase_glosses)

        hyp_sentence = reconstruct_clinical_english(emitted_phrase) if emitted_phrase else ""
        gloss_refs.append(target_glosses)
        gloss_hyps.append(emitted_phrase)
        word_refs.append(p["english"].lower().replace(".", "").replace(",", "").split())
        word_hyps.append(hyp_sentence.lower().replace(".", "").replace(",", "").split())

    return {
        "benchmark_label": "synthetic-transition continuous benchmark built from held-out dataset clips",
        "covered_phrases": covered,
        "total_phrases": len(phrases),
        "gloss_error_rate": round(compute_error_rate(gloss_refs, gloss_hyps), 4),
        "word_error_rate": round(compute_error_rate(word_refs, word_hyps), 4),
    }


def eval_nosign_rejection(recognizer: ContinuousISLRecognizer, dim: int) -> dict[str, float]:
    trans_dir = INCLUDE_DIR / f"transitions_test_{dim}"
    files = sorted(trans_dir.glob("*.npy"))
    if not files:
        return {"num_clips": 0, "nosign_rejection_rate": 0.0}
    rejected = 0
    for f in files:
        arr = np.load(f).astype(np.float32)
        g, _, _, _ = recognizer.infer_window(arr, apply_smoothing=False)
        if g == "NO_SIGN":
            rejected += 1
    return {
        "num_clips": len(files),
        "nosign_rejection_rate": round(rejected / len(files), 4),
    }


def eval_nmm_suite(seed: int) -> dict[str, object]:
    """Evaluate NMM detection, INCLUDE neutral-face FP rate, ablations, fusion & overhead."""
    set_deterministic_seed(seed)
    nmm_data_dir = BACKEND_DIR / "data" / "nmm"
    nmm_test_dir = INCLUDE_DIR / "nmm_20" / "test"

    # 1. Recorded NMM data check (per-class P/R/F1 on signer-independent split if present)
    recorded_clips = []
    if nmm_data_dir.exists():
        for cond_dir in sorted(nmm_data_dir.iterdir()):
            if not cond_dir.is_dir():
                continue
            for npy_path in sorted(cond_dir.glob("*.npy")):
                meta_path = npy_path.with_suffix(".json")
                if not meta_path.exists():
                    continue
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("consent_given"):
                    recorded_clips.append((npy_path, cond_dir.name, str(meta.get("signer_id", "unknown")), meta))

    signers = sorted({s for _, _, s, _ in recorded_clips})
    if len(recorded_clips) < 12 or len(signers) < 2:
        recorded_metrics: dict[str, object] = {
            "status": "not measured",
            "reason": "No sufficient multi-signer consented webcam NMM dataset recorded yet under backend/data/nmm/",
            "num_clips": len(recorded_clips),
            "num_signers": len(signers),
            "per_class_f1": "not measured",
            "confusion_matrix": "not measured",
            "learned_vs_rules": "not measured",
        }
    else:
        val_signer = signers[-1]
        classes = ["yn_question", "wh_question", "negation", "statement"]
        cm = {c: {p: 0 for p in classes} for c in classes}
        det_eval = NmmDetector()
        for npy_path, cond, sp_signer, meta in recorded_clips:
            if sp_signer != val_signer:
                continue
            arr = np.load(npy_path).astype(np.float32)
            det_eval.reset_calibration()
            if meta.get("calibration_mean") and meta.get("calibration_std"):
                det_eval.set_calibration(meta["calibration_mean"], meta["calibration_std"])
            ts = [i * 66 for i in range(len(arr))]
            tags, _ = det_eval.evaluate_span(arr, ts, glosses=meta.get("glosses", []))
            meaning = [t for t in tags if t.type in {"yn_question", "wh_question", "negation"}]
            pred = meaning[0].type if meaning else "statement"
            true_c = cond if cond in classes else "statement"
            cm[true_c][pred] += 1

        per_class = {}
        for c in classes:
            tp = cm[c][c]
            fp = sum(cm[t][c] for t in classes if t != c)
            fn = sum(cm[c][p] for p in classes if p != c)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_class[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

        recorded_metrics = {
            "status": "measured",
            "num_clips": len(recorded_clips),
            "num_signers": len(signers),
            "val_signer": val_signer,
            "per_class": per_class,
            "confusion_matrix": cm,
            "learned_vs_rules": "not measured (learned model skipped or no baseline gain)" if not (BACKEND_DIR / "models" / "nmm_classifier.pt").exists() else "model_present",
        }

    # 2. Neutral-face false-positive rate on INCLUDE test split
    test_npys = sorted(nmm_test_dir.rglob("*.npy")) if nmm_test_dir.exists() else []
    det_uncal = NmmDetector()
    det_cal = NmmDetector()
    det_no_pose = NmmDetector()

    eligible_clips = 0
    uncal_any_fp = 0
    uncal_meaning_fp = 0
    cal_any_fp = 0
    cal_strong_fp = 0
    no_pose_any_fp = 0
    cal_eligible = 0
    uncal_tag_counts: dict[str, int] = {}

    for p in test_npys:
        arr = np.load(p).astype(np.float32)
        if arr.ndim != 2 or arr.shape[1] != 20:
            continue
        valid_idx = np.where(arr[:, IDX_FACE_PRESENT] > 0.5)[0]
        if len(valid_idx) < 5:
            continue
        eligible_clips += 1
        ts = [int(i * (1000.0 / 15.0)) for i in range(len(arr))]

        # Uncalibrated population baseline
        tags_u, _ = det_uncal.evaluate_span(arr, ts, glosses=[])
        if tags_u:
            uncal_any_fp += 1
            for t in tags_u:
                uncal_tag_counts[t.type] = uncal_tag_counts.get(t.type, 0) + 1
            if any(t.type in {"yn_question", "wh_question", "negation"} for t in tags_u):
                uncal_meaning_fp += 1

        # Simulated per-clip neutral calibration (first 10 valid frames mean, stabilized with max(clip_std, pop_std))
        if len(valid_idx) >= 18:
            cal_eligible += 1
            calib_rows = arr[valid_idx[:10], :19]
            mean_c = calib_rows.mean(axis=0)
            std_c = np.maximum(calib_rows.std(axis=0), det_cal.pop_std)
            det_cal.set_calibration(mean_c, std_c)
            det_no_pose.set_calibration(mean_c, std_c)

            rest_start = int(valid_idx[10])
            rest_arr = arr[rest_start:]
            rest_ts = ts[rest_start:]
            tags_c, _ = det_cal.evaluate_span(rest_arr, rest_ts, glosses=[])
            if tags_c:
                cal_any_fp += 1
                if any(not t.possible for t in tags_c):
                    cal_strong_fp += 1

            rest_no_pose = rest_arr.copy()
            rest_no_pose[:, IDX_YAW_DEG] = float(mean_c[IDX_YAW_DEG])
            rest_no_pose[:, IDX_PITCH_DEG] = float(mean_c[IDX_PITCH_DEG])
            rest_no_pose[:, IDX_ROLL_DEG] = float(mean_c[IDX_ROLL_DEG])
            tags_np, _ = det_no_pose.evaluate_span(rest_no_pose, rest_ts, glosses=[])
            if tags_np:
                no_pose_any_fp += 1

    # 3. End-to-end deterministic phrase + safety fusion tests
    phrase_cases = [
        (["I", "SICK", "TODAY"], [], "I am sick today."),
        (
            ["I", "SICK", "TODAY"],
            [NmmTag("yn_question", 0.88, False, "brow raise 2.1 sd", 0, 500)],
            "Am I sick today?",
        ),
        (
            ["I", "SICK", "TODAY"],
            [NmmTag("wh_question", 0.85, False, "brow furrow 2.0 sd", 0, 500)],
            "Patient is asking a question: I SICK TODAY?",
        ),
        (
            ["I", "SICK", "TODAY"],
            [NmmTag("negation", 0.86, False, "head shake 3 crossings", 0, 500)],
            "I am not sick today.",
        ),
        (
            ["I", "SICK", "TODAY"],
            [NmmTag("yn_question", 0.56, True, "possible brow raise", 0, 500)],
            "Patient may be asking: Am I sick today?",
        ),
    ]
    e2e_results = []
    for glosses, tags, expected_prefix in phrase_cases:
        out_text = reconstruct_clinical_english(glosses, nmm=tags)
        gate = gate_prediction(0.90, out_text, nmm_tags=tags)
        ok = expected_prefix.lower() in out_text.lower()
        if tags and tags[0].possible:
            ok = ok and (gate.status == "needs_confirmation") and (not gate.should_tts)
        e2e_results.append({"glosses": glosses, "output": out_text, "status": gate.status, "should_tts": gate.should_tts, "passed": ok})

    # 4. Per-frame latency overhead benchmark (500 frames)
    bench_det = NmmDetector()
    bench_det.set_calibration([0.0] * 19, [0.05] * 16 + [2.0, 2.0, 2.0])
    sample_vec = np.zeros((20,), dtype=np.float32)
    sample_vec[IDX_FACE_PRESENT] = 1.0
    frame_latencies = []
    t_b = 1000
    for _ in range(500):
        t_b += 66
        t0 = time.perf_counter()
        bench_det.push_frame(sample_vec, t_b, collect=True)
        frame_latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "recorded_nmm": recorded_metrics,
        "include_neutral_fp": {
            "total_test_nmm_files": len(test_npys),
            "eligible_face_clips": eligible_clips,
            "uncalibrated_any_tag_fp_rate": round(uncal_any_fp / max(1, eligible_clips), 4),
            "uncalibrated_meaning_tag_fp_rate": round(uncal_meaning_fp / max(1, eligible_clips), 4),
            "uncalibrated_tag_counts": uncal_tag_counts,
            "calibrated_eligible_clips": cal_eligible,
            "calibrated_any_tag_fp_rate": round(cal_any_fp / max(1, cal_eligible), 4),
            "calibrated_strong_tag_fp_rate": round(cal_strong_fp / max(1, cal_eligible), 4),
            "ablation_no_head_pose_any_fp_rate": round(no_pose_any_fp / max(1, cal_eligible), 4),
        },
        "end_to_end_phrase_fusion": {
            "all_passed": all(r["passed"] for r in e2e_results),
            "cases": e2e_results,
        },
        "latency_overhead_ms": {
            "mean": round(float(np.mean(frame_latencies)), 4),
            "p50": round(float(np.percentile(frame_latencies, 50)), 4),
            "p95": round(float(np.percentile(frame_latencies, 95)), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MED-04 Full Held-Out INCLUDE Evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-seed", action="store_true", help="Also run seeds 42..46")
    parser.add_argument("--nmm", action="store_true", help="Also evaluate NMM module, FP rate, ablations & overhead")
    args = parser.parse_args()

    t_cold0 = time.perf_counter()
    recognizer = ContinuousISLRecognizer(seed=args.seed)
    cold_start_ms = (time.perf_counter() - t_cold0) * 1000.0

    vocab_data = json.loads((ROOT_DIR / "assets" / "clinical_vocabulary.json").read_text(encoding="utf-8"))
    clinical_glosses = {g for p in vocab_data["clinical_phrases"] for g in p["glosses"]}
    by_label_152 = load_test_manifest(152)

    iso_152 = eval_isolated_test(recognizer, by_label_152, clinical_glosses, simulate_unnormalized=False, seed=args.seed)
    iso_unnorm = eval_isolated_test(recognizer, by_label_152, clinical_glosses, simulate_unnormalized=True, seed=args.seed)
    cont_res = eval_continuous_synthetic_transitions(recognizer, by_label_152, seed=args.seed)
    nosign_res = eval_nosign_rejection(recognizer, 152)

    ablation_144 = None
    if MODEL_144_PATH.exists() and LABEL_MAP_144_PATH.exists():
        rec_144 = ContinuousISLRecognizer(
            seed=args.seed,
            expected_input_dim=144,
            model_path=MODEL_144_PATH,
            label_map_path=LABEL_MAP_144_PATH,
        )
        by_label_144 = load_test_manifest(144)
        ablation_144 = eval_isolated_test(rec_144, by_label_144, clinical_glosses, seed=args.seed)

    multi_seed_summary = None
    if args.multi_seed:
        t1s, t3s, ct1s, gers = [], [], [], []
        for s in (42, 43, 44, 45, 46):
            r_s = ContinuousISLRecognizer(seed=s)
            i_s = eval_isolated_test(r_s, by_label_152, clinical_glosses, seed=s)
            c_s = eval_continuous_synthetic_transitions(r_s, by_label_152, seed=s)
            t1s.append(i_s["all_top1"])
            t3s.append(i_s["all_top3"])
            ct1s.append(i_s["clinical_top1"])
            gers.append(c_s["gloss_error_rate"])
        multi_seed_summary = {
            "seeds": [42, 43, 44, 45, 46],
            "all_top1_mean_std": f"{np.mean(t1s):.4f} +/- {np.std(t1s):.4f}",
            "all_top3_mean_std": f"{np.mean(t3s):.4f} +/- {np.std(t3s):.4f}",
            "clinical_top1_mean_std": f"{np.mean(ct1s):.4f} +/- {np.std(ct1s):.4f}",
            "ger_mean_std": f"{np.mean(gers):.4f} +/- {np.std(gers):.4f}",
        }

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    nmm_res = eval_nmm_suite(args.seed) if args.nmm else None
    report = {
        "seed": args.seed,
        "device": str(recognizer.device),
        "platform": platform.platform(),
        "checkpoint_loaded": recognizer.checkpoint_loaded,
        "cold_start_ms": round(cold_start_ms, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "isolated_test_152": iso_152,
        "ablation_unnormalized_152": iso_unnorm,
        "ablation_no_face_144": ablation_144,
        "nosign_rejection_test": nosign_res,
        "continuous_benchmark": cont_res,
        "multi_seed": multi_seed_summary,
        "nmm_evaluation": nmm_res,
    }

    out_path = ROOT_DIR / "evaluation" / "latest_run.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== MED-04 Official INCLUDE Test Evaluation ===")
    print(f"Device: {report['device']} | Cold Start: {report['cold_start_ms']} ms | Peak RAM: {report['peak_rss_mb']} MB")
    print(f"All Classes ({iso_152['all_count']} clips): Top-1={iso_152['all_top1']:.2%}, Top-3={iso_152['all_top3']:.2%}")
    print(f"Clinical Subset ({iso_152['clinical_count']} clips): Top-1={iso_152['clinical_top1']:.2%}, Top-3={iso_152['clinical_top3']:.2%}")
    print(f"Ablation (Unnormalized): Top-1={iso_unnorm['all_top1']:.2%}, Top-3={iso_unnorm['all_top3']:.2%}")
    if ablation_144:
        print(f"Ablation (--no-face 144-dim): Top-1={ablation_144['all_top1']:.2%}, Top-3={ablation_144['all_top3']:.2%}")
    print(f"NO_SIGN Transition Rejection ({nosign_res['num_clips']} clips): {nosign_res['nosign_rejection_rate']:.2%}")
    print(f"Continuous ({cont_res['covered_phrases']}/{cont_res['total_phrases']} phrases): GER={cont_res['gloss_error_rate']:.2%}, WER={cont_res['word_error_rate']:.2%}")
    if multi_seed_summary:
        print(f"5-Seed Summary: Top-1={multi_seed_summary['all_top1_mean_std']}, Clinical Top-1={multi_seed_summary['clinical_top1_mean_std']}, GER={multi_seed_summary['ger_mean_std']}")
    if nmm_res:
        fp = nmm_res["include_neutral_fp"]
        lat = nmm_res["latency_overhead_ms"]
        print("=== MED-04 NMM Evaluation ===")
        print(f"Recorded Webcam NMM: {nmm_res['recorded_nmm']['status']} (clips={nmm_res['recorded_nmm']['num_clips']}, signers={nmm_res['recorded_nmm']['num_signers']})")
        print(f"INCLUDE Neutral FP (uncalibrated, n={fp['eligible_face_clips']}): any={fp['uncalibrated_any_tag_fp_rate']:.2%}, meaning={fp['uncalibrated_meaning_tag_fp_rate']:.2%}")
        print(f"INCLUDE Neutral FP (calibrated, n={fp['calibrated_eligible_clips']}): any={fp['calibrated_any_tag_fp_rate']:.2%}, strong={fp['calibrated_strong_tag_fp_rate']:.2%}, no_head_pose={fp['ablation_no_head_pose_any_fp_rate']:.2%}")
        print(f"End-to-End Phrase Fusion Passed: {nmm_res['end_to_end_phrase_fusion']['all_passed']} ({len(nmm_res['end_to_end_phrase_fusion']['cases'])} cases)")
        print(f"NMM Per-Frame Overhead: mean={lat['mean']} ms, p50={lat['p50']} ms, p95={lat['p95']} ms")


if __name__ == "__main__":
    main()
