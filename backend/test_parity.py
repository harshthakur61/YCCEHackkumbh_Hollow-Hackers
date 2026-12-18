"""Parity test between Python prepare_include.py and TypeScript mediapipe.ts."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from prepare_include import (
    FACE_BLENDSHAPE_KEYS,
    FEATURE_DIM_NO_FACE,
    FEATURE_DIM_WITH_FACE,
    UPPER_POSE_INDICES,
    build_normalized_feature_vector,
)


@dataclass
class Pt:
    x: float
    y: float
    z: float


def main() -> None:
    ts_path = ROOT_DIR / "frontend" / "src" / "services" / "mediapipe.ts"
    ts_src = ts_path.read_text(encoding="utf-8")

    # 1. Verify constants match mediapipe.ts
    assert f"FEATURE_DIM_WITH_FACE = {FEATURE_DIM_WITH_FACE}" in ts_src
    assert f"FEATURE_DIM_NO_FACE = {FEATURE_DIM_NO_FACE}" in ts_src

    for idx in UPPER_POSE_INDICES:
        assert str(idx) in ts_src, f"Missing pose index {idx} in mediapipe.ts"
    for key in FACE_BLENDSHAPE_KEYS:
        assert f"'{key}'" in ts_src, f"Missing blendshape key {key} in mediapipe.ts"

    assert re.search(r"Math\.max\(rawScale,\s*0\.05\)", ts_src), "Torso scale clamp mismatch"

    # 2. Verify numerical normalization parity on synthetic landmarks
    pose = [Pt(0.0, 0.0, 0.0) for _ in range(17)]
    pose[11] = Pt(0.4, 0.5, 0.0)  # left shoulder
    pose[12] = Pt(0.6, 0.5, 0.0)  # right shoulder -> center=(0.5, 0.5, 0.0), scale=0.2
    pose[15] = Pt(0.7, 0.3, 0.1)  # left wrist -> (1.0, -1.0, 0.5)

    hand0 = [Pt(0.5, 0.5, 0.0) for _ in range(21)]
    hand0[8] = Pt(0.7, 0.7, -0.2)  # index tip -> (1.0, 1.0, -1.0)

    face = [Pt(0.0, 0.0, 0.0) for _ in range(264)]
    face[1] = Pt(0.52, 0.34, 0.0)
    face[33] = Pt(0.46, 0.30, 0.0)
    face[263] = Pt(0.54, 0.30, 0.0)  # eyeMid=(0.50, 0.30) -> dy=0.2, dx=0.1

    blends = {"browInnerUp": 0.4, "jawOpen": 0.25}

    vec_152 = build_normalized_feature_vector([hand0], pose, face, blends, include_face=True)
    assert vec_152.shape == (152,)
    assert np.isclose(vec_152[8 * 3 + 0], 1.0, atol=1e-5)
    assert np.isclose(vec_152[8 * 3 + 1], 1.0, atol=1e-5)
    assert np.isclose(vec_152[8 * 3 + 2], -1.0, atol=1e-5)
    # Missing 2nd hand must be all zeros [63:126]
    assert np.allclose(vec_152[63:126], 0.0)
    # Pose index 15 is at offset 126 + 4*3 = 138
    assert np.allclose(vec_152[138:141], [1.0, -1.0, 0.5], atol=1e-5)
    # Face blendshapes & head tilt at [144:152]
    assert np.isclose(vec_152[144], 0.4, atol=1e-5)
    assert np.isclose(vec_152[147], 0.25, atol=1e-5)
    assert np.isclose(vec_152[150], 0.2, atol=1e-5)
    assert np.isclose(vec_152[151], 0.1, atol=1e-5)

    vec_144 = build_normalized_feature_vector([hand0], pose, face, blends, include_face=False)
    assert vec_144.shape == (144,)
    assert np.allclose(vec_144, vec_152[:144])

    print("FEATURE_PARITY_TEST_OK (Python <-> TypeScript 152-dim & 144-dim)")


if __name__ == "__main__":
    main()
