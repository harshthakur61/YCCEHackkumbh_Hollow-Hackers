"""Extract 152-dim (or 144-dim --no-face) MediaPipe features from AI4Bharat INCLUDE.

Matches frontend/src/services/mediapipe.ts 1:1:
- 21x2x3 = 126 hand landmarks
- 6x3 = 18 upper-body pose landmarks (indices 11, 12, 13, 14, 15, 16)
- 8 facial markers (6 blendshapes + 2 head-tilt/nod offsets), omitted when --no-face
- Shoulder-midpoint centering, shoulder-width scaling (>= 0.05), 15 FPS resampling.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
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
SPLIT_REPORT_PATH = ROOT_DIR / "evaluation" / "split_report.json"

FEATURE_DIM_WITH_FACE = 152
FEATURE_DIM_NO_FACE = 144

UPPER_POSE_INDICES = [11, 12, 13, 14, 15, 16]
FACE_BLENDSHAPE_KEYS = [
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
]

TASK_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}

_WORKER_LANDMARKERS: dict[str, Any] = {}
_WORKER_INCLUDE_FACE: bool = True
_WORKER_TS_MS: int = 0


def ensure_mediapipe_models(include_face: bool = True) -> dict[str, Path]:
    MODELS_MP_DIR.mkdir(parents=True, exist_ok=True)
    needed = ["hand_landmarker.task", "pose_landmarker_lite.task"]
    if include_face:
        needed.append("face_landmarker.task")

    paths: dict[str, Path] = {}
    for name in needed:
        dest = MODELS_MP_DIR / name
        if not dest.exists():
            url = TASK_URLS[name]
            print(f"[prepare_include] Downloading {name}...", flush=True)
            res = subprocess.run(["curl", "-fsSL", "-o", str(dest), url])
            if res.returncode == 60:
                subprocess.run(["curl", "-fsSLk", "-o", str(dest), url], check=True)
            elif res.returncode != 0:
                raise subprocess.CalledProcessError(res.returncode, url)
        paths[name] = dest
    return paths


def build_normalized_feature_vector(
    hands: list[list[Any]],
    pose: list[Any],
    face_landmarks: list[Any],
    blendshapes: dict[str, float],
    include_face: bool = True,
) -> np.ndarray:
    """Exact Python counterpart to buildNormalizedFeatureVector() in mediapipe.ts."""
    dim = FEATURE_DIM_WITH_FACE if include_face else FEATURE_DIM_NO_FACE
    features = np.zeros((dim,), dtype=np.float32)

    left_sh = pose[11] if len(pose) > 12 else None
    right_sh = pose[12] if len(pose) > 12 else None

    if left_sh is not None and right_sh is not None:
        cx = (left_sh.x + right_sh.x) * 0.5
        cy = (left_sh.y + right_sh.y) * 0.5
        cz = (left_sh.z + right_sh.z) * 0.5
        raw_scale = math.hypot(left_sh.x - right_sh.x, left_sh.y - right_sh.y)
    else:
        cx, cy, cz = 0.5, 0.5, 0.0
        raw_scale = 0.25

    scale = max(raw_scale, 0.05)

    # 1. Both hands: 2 * 21 * 3 = 126
    offset = 0
    for h in range(2):
        if h < len(hands) and len(hands[h]) >= 21:
            for i in range(21):
                lm = hands[h][i]
                features[offset] = (lm.x - cx) / scale
                features[offset + 1] = (lm.y - cy) / scale
                features[offset + 2] = (lm.z - cz) / scale
                offset += 3
        else:
            offset += 63

    # 2. Upper-body pose: 6 * 3 = 18
    for idx in UPPER_POSE_INDICES:
        if idx < len(pose):
            lm = pose[idx]
            features[offset] = (lm.x - cx) / scale
            features[offset + 1] = (lm.y - cy) / scale
            features[offset + 2] = (lm.z - cz) / scale
        offset += 3

    if include_face:
        # 3. Facial non-manual markers (8 floats)
        for key in FACE_BLENDSHAPE_KEYS:
            features[offset] = float(blendshapes.get(key, 0.0))
            offset += 1

        if len(face_landmarks) > 263:
            nose = face_landmarks[1]
            left_eye = face_landmarks[33]
            right_eye = face_landmarks[263]
            eye_mid_x = (left_eye.x + right_eye.x) * 0.5
            eye_mid_y = (left_eye.y + right_eye.y) * 0.5
            features[offset] = (nose.y - eye_mid_y) / scale
            features[offset + 1] = (nose.x - eye_mid_x) / scale

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _init_worker(model_paths: dict[str, str], include_face: bool) -> None:
    global _WORKER_INCLUDE_FACE
    _WORKER_INCLUDE_FACE = include_face

    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_paths["hand_landmarker.task"]),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    pose_opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_paths["pose_landmarker_lite.task"]),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    _WORKER_LANDMARKERS["hand"] = mp_vision.HandLandmarker.create_from_options(hand_opts)
    _WORKER_LANDMARKERS["pose"] = mp_vision.PoseLandmarker.create_from_options(pose_opts)

    if include_face:
        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_paths["face_landmarker.task"]),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        _WORKER_LANDMARKERS["face"] = mp_vision.FaceLandmarker.create_from_options(face_opts)


def extract_video_features(
    video_path: Path,
    target_fps: float = 15.0,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps <= 1.0:
        src_fps = 30.0
    step = max(1.0, src_fps / target_fps)

    global _WORKER_TS_MS
    frames_out: list[np.ndarray] = []
    frame_idx = 0
    next_sample = 0.0
    dt_ms = int(round(1000.0 / target_fps))

    hand_lm = _WORKER_LANDMARKERS["hand"]
    pose_lm = _WORKER_LANDMARKERS["pose"]
    face_lm = _WORKER_LANDMARKERS.get("face")

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx + 1e-6 >= next_sample:
                next_sample += step
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=rgb)

                _WORKER_TS_MS += dt_ms
                ts_ms = _WORKER_TS_MS
                h_res = hand_lm.detect_for_video(mp_image, ts_ms)
                p_res = pose_lm.detect_for_video(mp_image, ts_ms)
                f_res = face_lm.detect_for_video(mp_image, ts_ms) if face_lm else None

                hands = h_res.hand_landmarks or []
                pose = p_res.pose_landmarks[0] if p_res.pose_landmarks else []
                face = f_res.face_landmarks[0] if (f_res and f_res.face_landmarks) else []
                blend_map: dict[str, float] = {}
                if f_res and f_res.face_blendshapes:
                    for cat in f_res.face_blendshapes[0]:
                        blend_map[cat.category_name] = float(cat.score)

                feat = build_normalized_feature_vector(
                    hands, pose, face, blend_map, include_face=_WORKER_INCLUDE_FACE
                )
                frames_out.append(feat)
            frame_idx += 1
    finally:
        cap.release()

    if not frames_out:
        dim = FEATURE_DIM_WITH_FACE if _WORKER_INCLUDE_FACE else FEATURE_DIM_NO_FACE
        return np.zeros((1, dim), dtype=np.float32)
    return np.stack(frames_out, axis=0)


def _process_one(task: tuple[str, str, str, str, str]) -> tuple[str, str, str, str, str, int, str]:
    rel_path, label, category, split, npy_str = task
    video_path = INCLUDE_DIR / rel_path
    npy_path = Path(npy_str)
    if npy_path.exists():
        arr = np.load(npy_path)
        return rel_path, label, category, split, "unknown", int(arr.shape[0]), str(npy_path.relative_to(ROOT_DIR))

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    arr = extract_video_features(video_path, target_fps=15.0)
    np.save(npy_path, arr)
    return rel_path, label, category, split, "unknown", int(arr.shape[0]), str(npy_path.relative_to(ROOT_DIR))


def normalize_label(raw_folder: str) -> str:
    # e.g., "6. Ugly" -> "ugly", "83. big large" -> "biglarge"
    name = raw_folder.split(".", 1)[-1].strip().lower()
    return "".join(ch for ch in name if ch.isalnum())


def parse_split_entries(include_dir: Path) -> list[tuple[str, str, str, str]]:
    splits_dir = include_dir / "splits"
    entries: list[tuple[str, str, str, str]] = []
    for split_name, fname in [
        ("train", "include_train.txt"),
        ("val", "include_val.txt"),
        ("test", "include_test.txt"),
    ]:
        fpath = splits_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing official split file: {fpath}")
        for line in fpath.read_text(encoding="utf-8").splitlines():
            rel = line.strip()
            if not rel:
                continue
            parts = Path(rel).parts
            category = parts[0] if len(parts) > 0 else "unknown"
            label = normalize_label(parts[1]) if len(parts) > 1 else "unknown"
            entries.append((rel, label, category, split_name))
    return entries


def build_transition_corpus(
    manifest_rows: list[tuple[str, str, str, str, str, int, str]],
    dim: int,
    seed: int = 42,
) -> None:
    """Build rest/transition NO_SIGN clips from INCLUDE clips only (train/test kept strictly separate)."""
    rng = np.random.default_rng(seed)
    for split_name in ("train", "test"):
        out_dir = INCLUDE_DIR / f"transitions_{split_name}_{dim}"
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = list(out_dir.glob("*.npy"))
        if len(existing) >= 100:
            print(f"[transitions] {split_name}: {len(existing)} clips already cached", flush=True)
            continue

        split_clips = [
            ROOT_DIR / row[6]
            for row in manifest_rows
            if row[3] == split_name and row[5] >= 6 and (ROOT_DIR / row[6]).exists()
        ]
        if len(split_clips) < 2:
            continue

        target_count = 200 if split_name == "train" else 60
        for i in range(target_count):
            idx_a, idx_b = rng.choice(len(split_clips), size=2, replace=False)
            arr_a = np.load(split_clips[int(idx_a)]).astype(np.float32)
            arr_b = np.load(split_clips[int(idx_b)]).astype(np.float32)

            if i % 2 == 0:
                # Rest frames from clip start/end (hands down / idle)
                tail = arr_a[:3] if rng.random() < 0.5 else arr_a[-3:]
                rep = np.repeat(tail, 8, axis=0)[:24]
                rep += rng.normal(0.0, 0.002, size=rep.shape).astype(np.float32)
                clip = rep
            else:
                # Interpolated transition between end of clip A and start of clip B
                end_a = arr_a[-1]
                start_b = arr_b[0]
                alpha = np.linspace(0.0, 1.0, 24, dtype=np.float32)[:, None]
                clip = (1.0 - alpha) * end_a[None, :] + alpha * start_b[None, :]
            np.save(out_dir / f"nosign_{split_name}_{i:04d}.npy", clip)
        print(f"[transitions] Generated {target_count} NO_SIGN clips in {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe features for AI4Bharat INCLUDE")
    parser.add_argument("--no-face", action="store_true", help="Omit FaceLandmarker (144-dim ablation)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    include_face = not args.no_face
    dim = FEATURE_DIM_WITH_FACE if include_face else FEATURE_DIM_NO_FACE
    model_paths = ensure_mediapipe_models(include_face=include_face)
    model_strs = {k: str(v) for k, v in model_paths.items()}

    entries = parse_split_entries(INCLUDE_DIR)
    feat_root = INCLUDE_DIR / f"features_{dim}"

    tasks = []
    missing_videos = 0
    for rel, label, category, split in entries:
        vid_path = INCLUDE_DIR / rel
        if not vid_path.exists():
            resolved = None
            for ext in (".MP4", ".mp4", ".mov", ".MOV"):
                cand = vid_path.with_suffix(ext)
                if cand.exists():
                    resolved = cand
                    break
            if resolved is None:
                missing_videos += 1
                continue
            rel = str(resolved.relative_to(INCLUDE_DIR))
        npy_out = feat_root / Path(rel).with_suffix(".npy")
        tasks.append((rel, label, category, split, str(npy_out)))

    if missing_videos > 0:
        print(f"[WARNING] {missing_videos} videos from split files are not yet extracted on disk.", flush=True)
    if not tasks:
        print("[ERROR] No INCLUDE videos found on disk. Finish download_include.py first.", file=sys.stderr)
        sys.exit(1)

    print(
        f"[prepare_include] Extracting {len(tasks)} videos (dim={dim}, workers={args.workers})...",
        flush=True,
    )

    rows: list[tuple[str, str, str, str, str, int, str]] = []
    with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(model_strs, include_face)) as pool:
        for idx, res in enumerate(pool.imap_unordered(_process_one, tasks, chunksize=8), start=1):
            rows.append(res)
            if idx % 200 == 0 or idx == len(tasks):
                print(f"  Progress: {idx}/{len(tasks)} videos", flush=True)

    rows.sort(key=lambda r: r[0])
    manifest_path = INCLUDE_DIR / f"manifest_{dim}.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "category", "split", "signer", "frame_count", "npy_path"])
        writer.writerows(rows)

    # Save per-class split report
    per_class: dict[str, dict[str, int]] = {}
    totals = {"train": 0, "val": 0, "test": 0}
    for _, label, _, split, _, _, _ in rows:
        per_class.setdefault(label, {"train": 0, "val": 0, "test": 0})
        per_class[label][split] += 1
        totals[split] += 1

    SPLIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_REPORT_PATH.write_text(
        json.dumps(
            {
                "feature_dim": dim,
                "signer_independent": False,
                "signer_note": "INCLUDE filenames (MVI_XXXX.MOV) do not expose signer IDs; using official AI4Bharat train/val/test splits.",
                "totals": totals,
                "num_classes": len(per_class),
                "per_class": per_class,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    build_transition_corpus(rows, dim=dim, seed=args.seed)
    print(f"[prepare_include] Done! Manifest: {manifest_path} | Totals: {totals}", flush=True)


if __name__ == "__main__":
    main()
