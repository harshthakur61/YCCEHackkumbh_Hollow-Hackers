"""Extract 20-dim NMM features (16 blendshapes + 3 Euler angles + face_present) from INCLUDE.

Matches buildNmmFeatureVector() and extractHeadPoseEuler() in frontend/src/services/mediapipe.ts 1:1.
Computes population neutral-face baseline statistics from INCLUDE train split ONLY and saves
backend/models/nmm_population_stats.json. Also caches test-split NMM .npy files for FP evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp_lib
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT_DIR = Path(__file__).resolve().parent.parent
INCLUDE_DIR = ROOT_DIR / "backend" / "data" / "include"
MODELS_MP_DIR = ROOT_DIR / "backend" / "models" / "mediapipe"
POP_STATS_PATH = ROOT_DIR / "backend" / "models" / "nmm_population_stats.json"

NMM_DIM = 20
NMM_MAX_YAW_DEG = 35.0
NMM_MAX_PITCH_DEG = 30.0

NMM_BLENDSHAPE_KEYS = [
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "jawOpen",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthPucker",
    "cheekPuff",
]

_FACE_LM = None
_TS_MS = 0


def extract_head_pose_euler(matrix: np.ndarray | None) -> tuple[float, float, float]:
    """Extract (yaw_deg, pitch_deg, roll_deg) from row-major 4x4 transformation matrix."""
    if matrix is None or matrix.shape != (4, 4):
        return 0.0, 0.0, 0.0

    r00 = float(matrix[0, 0])
    r10 = float(matrix[1, 0])
    r11 = float(matrix[1, 1])
    r12 = float(matrix[1, 2])
    r20 = float(matrix[2, 0])
    r21 = float(matrix[2, 1])
    r22 = float(matrix[2, 2])

    sy = math.hypot(r00, r10)
    singular = sy < 1e-6
    pitch_rad = math.atan2(-r12, r11) if singular else math.atan2(r21, r22)
    yaw_rad = math.atan2(-r20, sy)
    roll_rad = 0.0 if singular else math.atan2(r10, r00)

    rad_to_deg = 180.0 / math.pi
    yaw = yaw_rad * rad_to_deg if math.isfinite(yaw_rad) else 0.0
    pitch = pitch_rad * rad_to_deg if math.isfinite(pitch_rad) else 0.0
    roll = roll_rad * rad_to_deg if math.isfinite(roll_rad) else 0.0
    return yaw, pitch, roll


def build_nmm_feature_vector(
    face_landmarks: list[Any],
    blendshapes: dict[str, float],
    matrix: np.ndarray | None,
) -> np.ndarray:
    """Exact Python counterpart to buildNmmFeatureVector() in mediapipe.ts."""
    out = np.zeros((NMM_DIM,), dtype=np.float32)
    offset = 0
    for key in NMM_BLENDSHAPE_KEYS:
        out[offset] = float(blendshapes.get(key, 0.0))
        offset += 1

    yaw, pitch, roll = extract_head_pose_euler(matrix)
    out[offset] = yaw
    out[offset + 1] = pitch
    out[offset + 2] = roll
    offset += 3

    has_face = len(face_landmarks) > 0 and len(blendshapes) > 0
    within_limits = abs(yaw) <= NMM_MAX_YAW_DEG and abs(pitch) <= NMM_MAX_PITCH_DEG
    out[offset] = 1.0 if (has_face and within_limits) else 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _init_worker(model_path: str) -> None:
    global _FACE_LM
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.30,
        min_face_presence_confidence=0.30,
    )
    _FACE_LM = mp_vision.FaceLandmarker.create_from_options(opts)


def _extract_one(task: tuple[str, str, str, bool]) -> tuple[str, str, str]:
    rel_vid, split, npy_str, overwrite = task
    npy_path = Path(npy_str)
    if npy_path.exists() and not overwrite:
        return rel_vid, split, str(npy_path)

    cap = cv2.VideoCapture(str(INCLUDE_DIR / rel_vid))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps <= 1.0:
        src_fps = 30.0
    step = max(1.0, src_fps / 15.0)

    frames: list[np.ndarray] = []
    idx = 0
    next_sample = 0.0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx + 1e-6 >= next_sample:
                next_sample += step
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                res = _FACE_LM.detect(
                    mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=rgb)
                )
                if not res.face_blendshapes:
                    h, w = rgb.shape[:2]
                    roi = np.ascontiguousarray(
                        rgb[0 : max(1, int(h * 0.58)), int(w * 0.22) : max(int(w * 0.22) + 1, int(w * 0.78))]
                    )
                    res = _FACE_LM.detect(
                        mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=roi)
                    )
                face_lms = res.face_landmarks[0] if res.face_landmarks else []
                blends = (
                    {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
                    if res.face_blendshapes
                    else {}
                )
                mat = (
                    res.facial_transformation_matrixes[0]
                    if res.facial_transformation_matrixes
                    else None
                )
                frames.append(build_nmm_feature_vector(face_lms, blends, mat))
            idx += 1
    finally:
        cap.release()

    arr = np.stack(frames, axis=0) if frames else np.zeros((1, NMM_DIM), dtype=np.float32)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, arr)
    return rel_vid, split, str(npy_path)


def compute_population_stats(train_npy_paths: list[Path]) -> dict[str, object]:
    """Compute neutral-face mean/std across valid face frames from INCLUDE train split."""
    valid_rows: list[np.ndarray] = []
    for p in train_npy_paths:
        arr = np.load(p).astype(np.float32)
        if arr.ndim == 2 and arr.shape[1] == NMM_DIM:
            mask = arr[:, 19] > 0.5
            if np.any(mask):
                valid_rows.append(arr[mask, :19])

    if not valid_rows:
        raise RuntimeError("No valid face frames found in INCLUDE train NMM clips.")

    all_valid = np.concatenate(valid_rows, axis=0)
    mean = all_valid.mean(axis=0)
    std = all_valid.std(axis=0)
    # Apply stability floors matching calibration spec (0.02 blendshapes, 1.5 deg head angles)
    floors = np.array([0.02] * 16 + [1.5, 1.5, 1.5], dtype=np.float32)
    std = np.maximum(std, floors)

    return {
        "feature_names": NMM_BLENDSHAPE_KEYS + ["yaw_deg", "pitch_deg", "roll_deg"],
        "num_train_frames": int(all_valid.shape[0]),
        "num_train_clips": len(valid_rows),
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 20-dim NMM features for INCLUDE")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--max-train", type=int, default=600, help="Cap train clips for fast population baseline")
    parser.add_argument("--max-test", type=int, default=816, help="Number of test clips for FP evaluation")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing .npy files")
    args = parser.parse_args()

    manifest = INCLUDE_DIR / "manifest_152.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}")

    model_path = MODELS_MP_DIR / "face_landmarker.task"
    nmm_root = INCLUDE_DIR / "nmm_20"

    train_tasks = []
    test_tasks = []
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"].strip().lower()
            rel = row["path"]
            npy_out = str(nmm_root / sp / Path(rel).with_suffix(".npy"))
            if sp == "train" and len(train_tasks) < args.max_train:
                train_tasks.append((rel, sp, npy_out, args.overwrite))
            elif sp == "test" and len(test_tasks) < args.max_test:
                test_tasks.append((rel, sp, npy_out, args.overwrite))

    tasks = train_tasks + test_tasks
    print(f"[prepare_nmm] Extracting NMM features for {len(train_tasks)} train + {len(test_tasks)} test INCLUDE clips...", flush=True)

    train_paths: list[Path] = []
    with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(str(model_path),)) as pool:
        for idx, (_, sp, npy_str) in enumerate(pool.imap_unordered(_extract_one, tasks, chunksize=8), start=1):
            if sp == "train":
                train_paths.append(Path(npy_str))
            if idx % 200 == 0 or idx == len(tasks):
                print(f"  Progress: {idx}/{len(tasks)}", flush=True)

    stats = compute_population_stats(train_paths)
    POP_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    POP_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[prepare_nmm] Saved population neutral-face stats -> {POP_STATS_PATH} ({stats['num_train_frames']} valid frames)", flush=True)


if __name__ == "__main__":
    main()
