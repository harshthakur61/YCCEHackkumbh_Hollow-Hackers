"""Unit tests for Step 5 sliding-window streaming recognizer."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from recognition import ContinuousISLRecognizer, FEATURE_DIM


def make_active_frame(seed_val: float) -> np.ndarray:
    arr = np.full((FEATURE_DIM,), seed_val, dtype=np.float32)
    return arr


def make_rest_frame() -> np.ndarray:
    return np.zeros((FEATURE_DIM,), dtype=np.float32)


def test_emit_once_and_repeat_after_rest() -> None:
    rec = ContinuousISLRecognizer(seed=42, stride=3, window_size=24, agree_n=2, cooldown_ms=450, end_silence_ms=550)

    # Simulate continuous signing for "STOMACH" across 12 frames (4 stride triggers)
    with patch.object(rec, "infer_window", return_value=("STOMACH", 0.92, 1.2, [("STOMACH", 0.92)])):
        ts = 1000
        for i in range(12):
            ts += 66
            out = rec.push_frame(make_active_frame(0.1 + 0.05 * (i % 2)), ts)
        assert out.phrase_glosses == ["STOMACH"], f"Expected ['STOMACH'], got {out.phrase_glosses}"

    # Return to rest for < END_SILENCE_MS (300ms) -> should NOT finalize yet, but resets last_emitted_gloss
    for _ in range(3):
        ts += 100
        out = rec.push_frame(make_rest_frame(), ts)
        assert out.state != "phrase_ready"

    # Wait past COOLDOWN_MS and repeat "STOMACH" after rest
    ts += 500
    with patch.object(rec, "infer_window", return_value=("STOMACH", 0.90, 1.2, [("STOMACH", 0.90)])):
        for i in range(12):
            ts += 66
            out = rec.push_frame(make_active_frame(0.2 + 0.05 * (i % 2)), ts)
        assert out.phrase_glosses == ["STOMACH", "STOMACH"], f"Expected repeat after rest, got {out.phrase_glosses}"

    # Idle for >= 550ms -> phrase_ready
    ts += 66
    rec.push_frame(make_rest_frame(), ts)
    ts += 600
    out = rec.push_frame(make_rest_frame(), ts)
    assert out.state == "phrase_ready" and out.phrase_glosses == ["STOMACH", "STOMACH"]


def test_no_sign_produces_no_output() -> None:
    rec = ContinuousISLRecognizer(seed=42, stride=3, window_size=24, agree_n=2)
    with patch.object(rec, "infer_window", return_value=("NO_SIGN", 0.95, 1.0, [("NO_SIGN", 0.95)])):
        ts = 2000
        for i in range(15):
            ts += 66
            out = rec.push_frame(make_active_frame(0.1 + 0.05 * (i % 2)), ts)
            assert out.state != "phrase_ready"
            assert out.phrase_glosses == []
    ts += 700
    out = rec.push_frame(make_rest_frame(), ts)
    assert out.state == "no_sign" and out.phrase_glosses == []


def test_one_and_five_gloss_phrases() -> None:
    rec = ContinuousISLRecognizer(seed=42, stride=3, window_size=24, agree_n=2, end_silence_ms=550)
    # 1-gloss phrase
    with patch.object(rec, "infer_window", return_value=("FEVER", 0.88, 1.1, [("FEVER", 0.88)])):
        ts = 3000
        for i in range(12):
            ts += 66
            rec.push_frame(make_active_frame(0.1 + 0.05 * (i % 2)), ts)
    ts += 66
    rec.push_frame(make_rest_frame(), ts)
    ts += 600
    out = rec.push_frame(make_rest_frame(), ts)
    assert out.state == "phrase_ready" and out.phrase_glosses == ["FEVER"]

    # 5-gloss phrase auto-flushes at 5 glosses
    glosses = ["I", "STOMACH", "PAIN", "FEVER", "TODAY"]
    idx = 0

    def fake_infer(*_args, **_kwargs):
        nonlocal idx
        g = glosses[min(idx // 2, 4)]
        idx += 1
        return g, 0.91, 1.0, [(g, 0.91)]

    with patch.object(rec, "infer_window", side_effect=fake_infer):
        for i in range(40):
            ts += 66
            out = rec.push_frame(make_active_frame(0.1 + 0.05 * (i % 2)), ts)
            if out.state == "phrase_ready":
                assert len(out.phrase_glosses) == 5
                break
        else:
            raise AssertionError("5-gloss phrase did not flush")


if __name__ == "__main__":
    test_emit_once_and_repeat_after_rest()
    test_no_sign_produces_no_output()
    test_one_and_five_gloss_phrases()
    print("STREAMING_RECOGNIZER_UNIT_TESTS_OK")
