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
from config import WINDOW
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


def main() -> None:
    parser = argparse.ArgumentParser(description="MED-04 Full Held-Out INCLUDE Evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-seed", action="store_true", help="Also run seeds 42..46")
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


if __name__ == "__main__":
    main()
