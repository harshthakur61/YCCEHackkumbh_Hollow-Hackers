"""Unit tests for Step 5 sliding-window streaming recognizer."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import END_SILENCE_MS
from recognition import ContinuousISLRecognizer, FEATURE_DIM


def make_active_frame(seed_val: float) -> np.ndarray:
    arr = np.full((FEATURE_DIM,), seed_val, dtype=np.float32)
    return arr


def make_rest_frame() -> np.ndarray:
    return np.zeros((FEATURE_DIM,), dtype=np.float32)


def test_emits_per_sign_while_moving() -> None:
    """Continuous mode: each sign is emitted the moment it is confirmed, with no
    need to go still first, while the running sequence is kept for the subtitle."""
    rec = ContinuousISLRecognizer(
        seed=42, stride=3, window_size=24, agree_n=2, cooldown_ms=450, end_silence_ms=550
    )

    emissions = []
    with patch.object(rec, "infer_window", return_value=("STOMACH", 0.92, 1.2, [("STOMACH", 0.92)])):
        ts = 1000
        for i in range(12):
            ts += 66
            out = rec.push_frame(make_active_frame(0.1 + 0.05 * (i % 2)), ts)
            if out.state == "phrase_ready":
                emissions.append(out)

    # Emitted while still moving (hands never left view).
    assert len(emissions) == 1, f"Expected one continuous emission, got {len(emissions)}"
    assert emissions[0].phrase_glosses == ["STOMACH"]

    # Brief rest (< END_SILENCE_MS) must not emit and must not clear the sequence.
    for _ in range(3):
        ts += 100
        out = rec.push_frame(make_rest_frame(), ts)
        assert out.state != "phrase_ready"

    # Resume with a new sign -> another emission without any stillness required.
    with patch.object(rec, "infer_window", return_value=("PAIN", 0.90, 1.2, [("PAIN", 0.90)])):
        emissions = []
        for i in range(12):
            ts += 66
            out = rec.push_frame(make_active_frame(0.2 + 0.05 * (i % 2)), ts)
            if out.state == "phrase_ready":
                emissions.append(out)

    assert len(emissions) == 1, f"Expected a second continuous emission, got {len(emissions)}"
    assert emissions[0].phrase_glosses == ["STOMACH", "PAIN"]

    # Settling past END_SILENCE_MS resets the running sequence (no emission).
    ts += 66
    rec.push_frame(make_rest_frame(), ts)
    ts += END_SILENCE_MS + 100
    out = rec.push_frame(make_rest_frame(), ts)
    assert out.state != "phrase_ready" and out.phrase_glosses == []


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


def test_running_sequence_is_bounded_by_max_phrase_glosses() -> None:
    """A single sign streams out immediately, and once the running sequence hits
    MAX_PHRASE_GLOSSES it resets so the next emission carries only the new sign."""
    rec = ContinuousISLRecognizer(seed=42, stride=3, window_size=24, agree_n=2, end_silence_ms=550)

    # 1-gloss phrase emits during signing, no silence required.
    with patch.object(rec, "infer_window", return_value=("FEVER", 0.88, 1.1, [("FEVER", 0.88)])):
        ts = 3000
        single = None
        for i in range(12):
            ts += 66
            out = rec.push_frame(make_active_frame(0.1 + 0.05 * (i % 2)), ts)
            if out.state == "phrase_ready":
                single = out
                break
    assert single is not None and single.phrase_glosses == ["FEVER"]

    # Sequence bound: emits keep the growing phrase until the cap, then reset.
    rec = ContinuousISLRecognizer(
        seed=42, stride=3, window_size=24, agree_n=2, end_silence_ms=550, max_phrase_glosses=3
    )
    glosses = ["YES", "PAIN", "FEVER", "WATER", "FOOD"]
    idx = 0

    def fake_infer(*_args, **_kwargs):
        nonlocal idx
        g = glosses[min(idx // 2, len(glosses) - 1)]
        idx += 1
        return g, 0.9, 1.0, [(g, 0.9)]

    emissions = []
    with patch.object(rec, "infer_window", side_effect=fake_infer):
        ts = 5000
        for _ in range(120):
            ts += 66
            out = rec.push_frame(make_active_frame(0.1 + 0.05 * (idx % 2)), ts)
            if out.state == "phrase_ready":
                emissions.append(list(out.phrase_glosses))

    assert len(emissions) >= 4, f"Expected multiple continuous emissions, got {emissions}"
    assert emissions[0] == ["YES"]
    assert emissions[1] == ["YES", "PAIN"]
    assert emissions[2] == ["YES", "PAIN", "FEVER"]
    assert emissions[3] == ["WATER"], f"sequence should reset at max, got {emissions[3]}"


if __name__ == "__main__":
    test_emits_per_sign_while_moving()
    test_no_sign_produces_no_output()
    test_running_sequence_is_bounded_by_max_phrase_glosses()
    print("STREAMING_RECOGNIZER_UNIT_TESTS_OK")
