"""ISL pipeline verification: model dim, vocabulary, normalization parity, WS integration."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np

from config import FEATURE_DIM_NO_FACE, FEATURE_DIM_WITH_FACE
from clinical import BASIC_ISL_SENTENCES, reconstruct_clinical_english
from inference_ws import _create_live_recognizer, _select_model_paths, build_isl_status
from recognition import ISL_TARGET_SIGNS


def test_live_model_is_144_dim() -> None:
    rec = _create_live_recognizer()
    assert rec.input_dim == FEATURE_DIM_NO_FACE == 144, (
        f"Live model input_dim={rec.input_dim}, expected 144"
    )
    assert rec.window_size > 0
    print(f"[OK] Live model {rec.model_name}: input_dim={rec.input_dim}, window={rec.window_size}, vocab={len(rec.vocab)}")


def test_landmark_dimension_enforced() -> None:
    rec = _create_live_recognizer()
    good = np.zeros((FEATURE_DIM_NO_FACE,), dtype=np.float32)
    out = rec.push_frame(good.tolist(), 1000)
    assert out.state in {"no_sign", "signing", "phrase_ready"}
    try:
        rec.push_frame(np.zeros((FEATURE_DIM_WITH_FACE,), dtype=np.float32).tolist(), 1000)
        raise AssertionError("152-dim frame should have been rejected by a 144-dim model")
    except ValueError:
        pass
    print("[OK] 144-dim frame accepted, 152-dim frame rejected with ValueError")


def test_basic_isl_mapping() -> None:
    expected = {
        "HELLO": "Hello.",
        "YES": "Yes.",
        "NO": "No.",
        "HELP": "I need help.",
        "PAIN": "I have pain.",
        "WATER": "I need water.",
        "FOOD": "I need food.",
        "DOCTOR": "I need a doctor.",
        "MEDICINE": "I need medicine.",
        "FEVER": "I have fever.",
        "THANKYOU": "Thank you.",
    }
    assert BASIC_ISL_SENTENCES == expected, f"Mapping mismatch: {BASIC_ISL_SENTENCES}"
    for sign, sentence in expected.items():
        assert reconstruct_clinical_english([sign]) == sentence, (
            f"{sign} -> {reconstruct_clinical_english([sign])!r}, expected {sentence!r}"
        )
    # Sequence order is preserved.
    assert reconstruct_clinical_english(["WATER", "PAIN"]) == "I need water. I have pain."
    # A leading filler pronoun must not cause the sign meaning to be dropped.
    assert reconstruct_clinical_english(["I", "PAIN"]) == "I have pain."
    assert reconstruct_clinical_english(["I", "FEVER"]) == "I have fever."
    print("[OK] All 11 basic ISL glosses map to the required clinical sentences (order preserved)")


def test_multi_sign_reconstruction_uses_every_gloss() -> None:
    # A recognised sequence must be reconstructed with ALL signs, never dropped.
    cases = {
        ("I", "HEAD", "PAIN"): "I have pain in my head.",
        ("I", "STOMACH", "PAIN"): "I have pain in my stomach.",
        ("I", "CHEST", "PAIN"): "I have pain in my chest.",
        ("MOTHER", "HEAD", "PAIN"): "My mother has pain in her head.",
    }
    for glosses, expected in cases.items():
        actual = reconstruct_clinical_english(list(glosses))
        assert actual == expected, f"{glosses} -> {actual!r}, expected {expected!r}"
        for g in glosses:
            if g == "I":
                continue
            assert g.lower() in actual.lower(), f"gloss {g} dropped from {actual!r}"
    # Regression: the reported bug produced "I am." for ["I", "HEAD", "PAIN"].
    assert reconstruct_clinical_english(["I", "HEAD", "PAIN"]) != "I am."
    print("[OK] Sequence reconstruction uses every sign (e.g. I HEAD PAIN -> 'I have pain in my head.')")


def test_frontend_backend_normalization_parity() -> None:
    ts_path = ROOT_DIR / "frontend" / "src" / "services" / "mediapipe.ts"
    ts = ts_path.read_text(encoding="utf-8")

    # Identical feature dimensions.
    assert re.search(r"FEATURE_DIM_NO_FACE\s*=\s*144", ts), "TS 144-dim constant missing/changed"
    assert re.search(r"FEATURE_DIM_WITH_FACE\s*=\s*152", ts), "TS 152-dim constant missing/changed"

    # Identical normalization: shoulder-midpoint centering + shoulder-width scaling (floor 0.05).
    assert "* 0.5" in ts and "(leftShoulder.x + rightShoulder.x)" in ts, "TS shoulder-centering changed"
    assert "Math.max(rawScale, 0.05)" in ts, "TS shoulder-scale floor changed (must be 0.05)"
    assert re.search(r"UPPER_POSE_INDICES\s*=\s*\[11,\s*12,\s*13,\s*14,\s*15,\s*16\]", ts), (
        "TS upper-pose indices changed"
    )
    # Hand block is 2 * 21 * 3 = 126 followed by 18 pose dims = 144.
    assert "2 * 21 * 3 = 126" in ts, "TS hand-block layout changed"
    print("[OK] Frontend/backend normalization constants and formula are identical (144-dim)")


def test_isl_status_endpoint_shape() -> None:
    status = build_isl_status()
    assert status["status"] == "ok"
    assert status["feature_dim"] == 144
    assert set(status["target_signs"].keys()) == set(ISL_TARGET_SIGNS)
    for sign in status["supported_target_signs"]:
        assert status["target_signs"][sign] is True
    for sign in status["missing_target_signs"]:
        assert status["target_signs"][sign] is False
    assert set(status["supported_target_signs"]) | set(status["missing_target_signs"]) == set(
        ISL_TARGET_SIGNS
    )
    print(
        f"[OK] /api/isl_status -> model={status['model']}, "
        f"supported={status['supported_target_signs']}, missing={status['missing_target_signs']}"
    )


def test_websocket_integration() -> None:
    from fastapi.testclient import TestClient

    import main

    client = TestClient(main.app)

    # HTTP status endpoint is live.
    resp = client.get("/api/isl_status")
    assert resp.status_code == 200
    assert resp.json()["feature_dim"] == 144

    with client.websocket_connect("/ws/inference/pytest-room?role=patient") as ws:
        # Correct 144-dim frame -> landmark_ack with a state field.
        ws.send_json(
            {
                "type": "landmarks",
                "frame_id": 1,
                "sequence_number": 1,
                "frame_timestamp": 1000,
                "features": [0.0] * FEATURE_DIM_NO_FACE,
            }
        )
        ack = ws.receive_json()
        assert ack["type"] == "landmark_ack", ack
        assert "state" in ack

        # Wrong dim -> explicit error, exception not swallowed.
        ws.send_json(
            {
                "type": "landmarks",
                "frame_id": 2,
                "sequence_number": 2,
                "frame_timestamp": 1100,
                "features": [0.0] * FEATURE_DIM_WITH_FACE,
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error", err
        assert "mismatch" in err["message"].lower()

        # Reset round-trip.
        ws.send_json({"type": "reset_recognizer"})
        reset = ws.receive_json()
        assert reset["type"] == "recognizer_reset", reset

    print("[OK] WebSocket /ws/inference accepts 144-dim frames, rejects 152-dim, handles reset")


if __name__ == "__main__":
    test_live_model_is_144_dim()
    test_landmark_dimension_enforced()
    test_basic_isl_mapping()
    test_multi_sign_reconstruction_uses_every_gloss()
    test_frontend_backend_normalization_parity()
    test_isl_status_endpoint_shape()
    test_websocket_integration()
    print("ISL_PIPELINE_TESTS_OK")
