"""Unit tests for backend/nmm.py (detectors, quality gate, conflicts, <10ms speed)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from nmm import (
    IDX_BROW_DOWN_L,
    IDX_BROW_DOWN_R,
    IDX_BROW_INNER_UP,
    IDX_EYE_WIDE_L,
    IDX_EYE_WIDE_R,
    IDX_FACE_PRESENT,
    IDX_JAW_OPEN,
    IDX_PITCH_DEG,
    IDX_YAW_DEG,
    NmmDetector,
)


def make_neutral_span(n_frames: int = 18) -> tuple[np.ndarray, list[int]]:
    arr = np.zeros((n_frames, 20), dtype=np.float32)
    arr[:, IDX_FACE_PRESENT] = 1.0
    ts = [1000 + i * 66 for i in range(n_frames)]
    return arr, ts


def test_yn_question_brow_raise() -> None:
    det = NmmDetector()
    det.set_calibration([0.0] * 19, [0.05] * 16 + [2.0, 2.0, 2.0])
    arr, ts = make_neutral_span(16)
    arr[2:14, IDX_BROW_INNER_UP] = 0.12  # z = 2.4 sd for ~726 ms
    tags, quality = det.evaluate_span(arr, ts, glosses=["I", "SICK", "TODAY"])
    assert quality == "ok"
    assert any(t.type == "yn_question" and not t.possible for t in tags), f"Expected strong yn_question, got {tags}"


def test_wh_question_and_conflict_suppression() -> None:
    det = NmmDetector()
    det.set_calibration([0.0] * 19, [0.05] * 16 + [2.0, 2.0, 2.0])
    arr, ts = make_neutral_span(16)
    arr[2:14, IDX_BROW_DOWN_L] = 0.11  # z = 2.2 sd furrow
    arr[2:14, IDX_BROW_DOWN_R] = 0.11
    arr[2:14, IDX_BROW_INNER_UP] = 0.08  # concurrent brow raise must NOT trigger yn_question
    tags, _ = det.evaluate_span(arr, ts, glosses=["I", "SICK", "TODAY"])
    types = {t.type for t in tags}
    assert "wh_question" in types and "yn_question" not in types, f"Conflict failed: {tags}"


def test_negation_head_shake() -> None:
    det = NmmDetector()
    det.set_calibration([0.0] * 19, [0.05] * 16 + [2.0, 2.0, 2.0])
    arr, ts = make_neutral_span(18)
    # 3-cycle horizontal head shake +/- 10 deg (20 deg peak-to-peak, >= 3 crossings)
    arr[:, IDX_YAW_DEG] = 10.0 * np.sin(np.linspace(0, 4 * np.pi, 18))
    tags, _ = det.evaluate_span(arr, ts, glosses=["I", "SICK", "TODAY"])
    assert any(t.type == "negation" for t in tags), f"Expected negation head shake, got {tags}"


def test_affirmation_and_emphasis() -> None:
    det = NmmDetector()
    det.set_calibration([0.0] * 19, [0.05] * 16 + [2.0, 2.0, 2.0])
    arr, ts = make_neutral_span(16)
    arr[:, IDX_PITCH_DEG] = 10.0 * np.sin(np.linspace(0, 4 * np.pi, 16))
    arr[4:12, IDX_EYE_WIDE_L] = 0.20  # z = 4.0 sd for ~530 ms
    arr[4:12, IDX_EYE_WIDE_R] = 0.20
    arr[4:12, IDX_JAW_OPEN] = 0.25
    tags, _ = det.evaluate_span(arr, ts, glosses=["I", "SICK", "TODAY"])
    types = {t.type for t in tags}
    assert "affirmation" in types and "emphasis" in types, f"Expected affirmation + emphasis, got {tags}"


def test_face_unavailable_and_uncalibrated() -> None:
    det = NmmDetector()
    arr, ts = make_neutral_span(15)
    arr[:, IDX_FACE_PRESENT] = 0.0
    arr[:, IDX_BROW_INNER_UP] = 0.9
    tags, quality = det.evaluate_span(arr, ts, glosses=["I", "SICK", "TODAY"])
    assert quality == "unavailable" and tags == [], "Face unavailable must emit zero tags"

    # Uncalibrated fallback caps confidence at <= 0.68 ("possible")
    arr2, ts2 = make_neutral_span(15)
    arr2[:, IDX_BROW_INNER_UP] = 0.55
    tags2, quality2 = det.evaluate_span(arr2, ts2, glosses=["I", "SICK", "TODAY"])
    assert quality2 == "uncalibrated"
    assert len(tags2) >= 1 and all(t.confidence <= 0.68 and t.possible for t in tags2)


def test_latency_under_10ms() -> None:
    det = NmmDetector()
    det.set_calibration([0.0] * 19, [0.05] * 16 + [2.0, 2.0, 2.0])
    arr, ts = make_neutral_span(24)
    t0 = time.perf_counter()
    for i in range(24):
        det.push_frame(arr[i], ts[i], collect=True)
    _, _, fin_ms = det.finalize_span(glosses=["I", "SICK", "TODAY"])
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_frame_ms = total_ms / 24.0
    assert per_frame_ms < 10.0 and fin_ms < 10.0, f"Latency too high: per_frame={per_frame_ms:.2f}ms, fin={fin_ms:.2f}ms"


if __name__ == "__main__":
    test_yn_question_brow_raise()
    test_wh_question_and_conflict_suppression()
    test_negation_head_shake()
    test_affirmation_and_emphasis()
    test_face_unavailable_and_uncalibrated()
    test_latency_under_10ms()
    print("NMM_DETECTOR_UNIT_TESTS_OK")
