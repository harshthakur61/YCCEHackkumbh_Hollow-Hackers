"""MED-04 FastAPI backend entrypoint (WebRTC signaling + health)."""

from __future__ import annotations

import logging
from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from datetime import datetime, timezone
import json
import re
from pathlib import Path
import numpy as np

from config import FEATURE_DIM_NO_FACE
from inference_ws import build_isl_status, inference_endpoint
from recognition import FEATURE_DIM, ISL_TARGET_SIGNS
from signaling import room_manager, signaling_endpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(title="MED-04 Telehealth Backend", version="0.1.0")

# Allow LAN access from a second laptop on the same Wi-Fi
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ISL_VIDEOS_DIR = Path(__file__).resolve().parent.parent / "assets" / "isl_videos"
if ISL_VIDEOS_DIR.exists():
    app.mount("/isl_videos", StaticFiles(directory=str(ISL_VIDEOS_DIR)), name="isl_videos")


@app.get("/health")
async def health() -> dict[str, object]:
    """Health check endpoint for local and LAN verification."""
    return {
        "status": "ok",
        "service": "med-04-backend",
        "active_rooms": len(room_manager.rooms),
    }


@app.get("/api/vocabulary")
async def get_vocabulary() -> dict[str, object]:
    """Serve clinical vocabulary and phrase metadata."""
    vocab_path = Path(__file__).resolve().parent.parent / "assets" / "clinical_vocabulary.json"
    if not vocab_path.exists():
        return {"gloss_vocabulary": [], "clinical_phrases": []}
    return json.loads(vocab_path.read_text(encoding="utf-8"))


@app.get("/api/gloss_poses")
async def get_gloss_poses() -> dict[str, list[list[float]]]:
    """Serve one representative normalized pose clip (15 frames x 144) per recorded gloss."""
    poses: dict[str, list[list[float]]] = {}
    if not DATA_CLINICAL_DIR.exists():
        return poses
    for label_dir in sorted(DATA_CLINICAL_DIR.iterdir()):
        if not label_dir.is_dir() or label_dir.name == "NO_SIGN":
            continue
        files = sorted(label_dir.glob("*.npy"))
        if not files:
            continue
        arr = np.load(files[0]).astype(np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 144:
            # Subsample 30 -> 15 frames and keep hand + upper-pose [0:144]
            sampled = np.round(arr[::2, :144], 3)
            poses[label_dir.name] = sampled.tolist()
    return poses


DATA_CLINICAL_DIR = Path(__file__).resolve().parent / "data" / "clinical"
DATA_NMM_DIR = Path(__file__).resolve().parent / "data" / "nmm"
DATA_ISL_DIR = Path(__file__).resolve().parent / "data" / "isl"
ALLOWED_NMM_CONDITIONS = {"statement", "yn_question", "wh_question", "negation"}


class SaveSampleRequest(BaseModel):
    sign_label: str
    signer_id: str
    frames: list[list[float]]


class SaveIslSampleRequest(BaseModel):
    sign_label: str
    signer_id: str
    frames: list[list[float]]


class SaveNmmSampleRequest(BaseModel):
    phrase_id: str
    glosses: list[str]
    condition: str
    signer_id: str
    consent_given: bool
    nmm_frames: list[list[float]]
    calibration_mean: list[float] | None = None
    calibration_std: list[float] | None = None
    fps: int = 15


def _sanitize_token(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", value.strip())
    return cleaned or fallback


@app.post("/dataset/save_sample")
async def save_dataset_sample(payload: SaveSampleRequest) -> dict[str, object]:
    """Save a (30, FEATURE_DIM) normalized keypoint clip as a .npy file."""
    label = _sanitize_token(payload.sign_label.upper(), "UNKNOWN")
    signer = _sanitize_token(payload.signer_id, "signerA")

    arr = np.asarray(payload.frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 30 or arr.shape[1] != FEATURE_DIM:
        raise HTTPException(
            status_code=400,
            detail=f"Expected frames shape (30, {FEATURE_DIM}), got {tuple(arr.shape)}",
        )
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    label_dir = DATA_CLINICAL_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)

    existing = list(label_dir.glob(f"{signer}_*.npy"))
    next_idx = len(existing)
    out_path = label_dir / f"{signer}_{next_idx:04d}.npy"
    while out_path.exists():
        next_idx += 1
        out_path = label_dir / f"{signer}_{next_idx:04d}.npy"

    np.save(out_path, arr)
    total_for_label = len(list(label_dir.glob("*.npy")))
    return {
        "status": "saved",
        "sign_label": label,
        "signer_id": signer,
        "path": str(out_path),
        "label_count": total_for_label,
    }


@app.get("/dataset/stats")
async def dataset_stats() -> dict[str, object]:
    """Return recorded sample counts per sign label and signer."""
    counts: dict[str, int] = {}
    signers: set[str] = set()
    total = 0
    if DATA_CLINICAL_DIR.exists():
        for label_dir in sorted(DATA_CLINICAL_DIR.iterdir()):
            if not label_dir.is_dir():
                continue
            files = list(label_dir.glob("*.npy"))
            counts[label_dir.name] = len(files)
            total += len(files)
            for f in files:
                parts = f.stem.rsplit("_", 1)
                if parts:
                    signers.add(parts[0])
    return {"counts": counts, "total": total, "signers": sorted(signers)}


@app.post("/dataset/save_nmm")
async def save_nmm_sample(payload: SaveNmmSampleRequest) -> dict[str, object]:
    """Save a consent-gated (T, 20) NMM feature clip + metadata JSON under backend/data/nmm/."""
    if not payload.consent_given:
        raise HTTPException(
            status_code=400,
            detail="Explicit signer consent checkbox is required before saving NMM features.",
        )

    condition = payload.condition.strip().lower()
    if condition not in ALLOWED_NMM_CONDITIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid NMM condition {condition!r}; expected one of {sorted(ALLOWED_NMM_CONDITIONS)}",
        )

    signer = _sanitize_token(payload.signer_id, "signerA")
    phrase_id = _sanitize_token(payload.phrase_id, "cp-01")

    arr = np.asarray(payload.nmm_frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 5 or arr.shape[1] != 20:
        raise HTTPException(
            status_code=400,
            detail=f"Expected nmm_frames shape (T >= 5, 20), got {tuple(arr.shape)}",
        )
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    cond_dir = DATA_NMM_DIR / condition
    cond_dir.mkdir(parents=True, exist_ok=True)
    existing = list(cond_dir.glob(f"{signer}_{phrase_id}_*.npy"))
    idx = len(existing)
    npy_path = cond_dir / f"{signer}_{phrase_id}_{idx:04d}.npy"
    while npy_path.exists():
        idx += 1
        npy_path = cond_dir / f"{signer}_{phrase_id}_{idx:04d}.npy"

    np.save(npy_path, arr)
    meta_path = npy_path.with_suffix(".json")
    meta = {
        "signer_id": signer,
        "phrase_id": phrase_id,
        "glosses": [str(g).upper() for g in payload.glosses],
        "condition": condition,
        "num_frames": int(arr.shape[0]),
        "feature_dim": 20,
        "fps": payload.fps,
        "consent_given": True,
        "calibration_mean": payload.calibration_mean,
        "calibration_std": payload.calibration_std,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "status": "saved",
        "condition": condition,
        "signer_id": signer,
        "phrase_id": phrase_id,
        "num_frames": int(arr.shape[0]),
        "condition_count": len(list(cond_dir.glob("*.npy"))),
    }


@app.get("/dataset/nmm_stats")
async def nmm_stats() -> dict[str, object]:
    """Return recorded NMM clip counts per condition and distinct signers."""
    counts: dict[str, int] = {c: 0 for c in sorted(ALLOWED_NMM_CONDITIONS)}
    signers: set[str] = set()
    total = 0
    if DATA_NMM_DIR.exists():
        for cond_dir in sorted(DATA_NMM_DIR.iterdir()):
            if not cond_dir.is_dir():
                continue
            files = list(cond_dir.glob("*.npy"))
            counts[cond_dir.name] = len(files)
            total += len(files)
            for f in files:
                signers.add(f.stem.split("_", 1)[0])
    return {"counts": counts, "total": total, "signers": sorted(signers)}


@app.get("/api/isl_status")
async def isl_status() -> dict[str, object]:
    """Report the live checkpoint, feature dim, and which target signs it supports."""
    return build_isl_status()


@app.post("/dataset/save_isl")
async def save_isl_sample(payload: SaveIslSampleRequest) -> dict[str, object]:
    """Save a (T, 144) normalized hand+pose clip (no face) for custom ISL training."""
    label = _sanitize_token(payload.sign_label.upper(), "UNKNOWN")
    signer = _sanitize_token(payload.signer_id, "signerA")

    arr = np.asarray(payload.frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 10 or arr.shape[1] != FEATURE_DIM_NO_FACE:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Expected frames shape (T >= 10, {FEATURE_DIM_NO_FACE}), got {tuple(arr.shape)}"
            ),
        )
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    label_dir = DATA_ISL_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)

    existing = list(label_dir.glob(f"{signer}_*.npy"))
    next_idx = len(existing)
    out_path = label_dir / f"{signer}_{next_idx:04d}.npy"
    while out_path.exists():
        next_idx += 1
        out_path = label_dir / f"{signer}_{next_idx:04d}.npy"

    np.save(out_path, arr)
    total_for_label = len(list(label_dir.glob("*.npy")))
    return {
        "status": "saved",
        "sign_label": label,
        "signer_id": signer,
        "num_frames": int(arr.shape[0]),
        "feature_dim": int(arr.shape[1]),
        "path": str(out_path),
        "label_count": total_for_label,
    }


@app.get("/dataset/isl_stats")
async def isl_stats() -> dict[str, object]:
    """Return recorded custom-ISL clip counts per sign and distinct signers."""
    counts: dict[str, int] = {}
    signers: set[str] = set()
    total = 0
    if DATA_ISL_DIR.exists():
        for label_dir in sorted(DATA_ISL_DIR.iterdir()):
            if not label_dir.is_dir():
                continue
            files = list(label_dir.glob("*.npy"))
            counts[label_dir.name] = len(files)
            total += len(files)
            for f in files:
                signers.add(f.stem.rsplit("_", 1)[0])
    return {
        "counts": counts,
        "total": total,
        "signers": sorted(signers),
        "target_signs": ISL_TARGET_SIGNS,
    }


@app.websocket("/ws/signaling/{room_id}")
async def ws_signaling(
    websocket: WebSocket,
    room_id: str,
    role: str = Query(default="guest"),
    peer_id: str = Query(default=""),
) -> None:
    """WebSocket signaling endpoint for WebRTC offer/answer/ICE relay."""
    await signaling_endpoint(websocket, room_id=room_id, role=role, peer_id=peer_id)


@app.websocket("/ws/inference/{room_id}")
async def ws_inference(
    websocket: WebSocket,
    room_id: str,
    role: str = Query(default="patient"),
) -> None:
    """Persistent WebSocket for landmark streaming, ISL recognition, and predictions."""
    await inference_endpoint(websocket, room_id=room_id, role=role)
