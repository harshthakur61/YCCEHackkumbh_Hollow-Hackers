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
from prepare_nmm import (
    NMM_BLENDSHAPE_KEYS,
    NMM_DIM,
    NMM_MAX_PITCH_DEG,
    NMM_MAX_YAW_DEG,
    build_nmm_feature_vector,
    extract_head_pose_euler,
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

    # 3. Verify NMM 20-dim layout, blendshape keys, Euler extraction & face limits
    assert f"NMM_DIM = {NMM_DIM}" in ts_src
    assert f"NMM_MAX_YAW_DEG = {int(NMM_MAX_YAW_DEG)}" in ts_src
    assert f"NMM_MAX_PITCH_DEG = {int(NMM_MAX_PITCH_DEG)}" in ts_src
    for key in NMM_BLENDSHAPE_KEYS:
        assert f"'{key}'" in ts_src, f"Missing NMM blendshape key {key} in mediapipe.ts"

    # Rotation matrix corresponding to ~15 deg yaw around Y axis
    rad = np.deg2rad(15.0)
    mat_yaw = np.array(
        [
            [np.cos(rad), 0.0, np.sin(rad), 1.0],
            [0.0, 1.0, 0.0, 2.0],
            [-np.sin(rad), 0.0, np.cos(rad), -50.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    yaw, pitch, roll = extract_head_pose_euler(mat_yaw)
    assert np.isclose(yaw, 15.0, atol=1e-3), f"Expected yaw=15, got {yaw}"
    assert np.isclose(pitch, 0.0, atol=1e-3)
    assert np.isclose(roll, 0.0, atol=1e-3)

    nmm_vec = build_nmm_feature_vector(face, {"browInnerUp": 0.65, "jawOpen": 0.30}, mat_yaw)
    assert nmm_vec.shape == (20,)
    assert np.isclose(nmm_vec[0], 0.65, atol=1e-5)  # browInnerUp at index 0
    assert np.isclose(nmm_vec[9], 0.30, atol=1e-5)  # jawOpen at index 9
    assert np.isclose(nmm_vec[16], 15.0, atol=1e-3)  # yaw_deg
    assert nmm_vec[19] == 1.0  # face_present within +/-35 deg yaw

    # Extreme yaw (>35 deg) must set face_present = 0.0
    rad45 = np.deg2rad(45.0)
    mat_45 = np.array(
        [
            [np.cos(rad45), 0.0, np.sin(rad45), 1.0],
            [0.0, 1.0, 0.0, 2.0],
            [-np.sin(rad45), 0.0, np.cos(rad45), -50.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    nmm_turned = build_nmm_feature_vector(face, {"browInnerUp": 0.65}, mat_45)
    assert nmm_turned[19] == 0.0, "Turned face >35 deg must mark face_present=0.0"

    print("FEATURE_PARITY_TEST_OK (Python <-> TypeScript 152-dim, 144-dim & 20-dim NMM)")


if __name__ == "__main__":
    main()
