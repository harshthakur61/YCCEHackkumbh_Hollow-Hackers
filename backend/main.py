"""MED-04 FastAPI backend entrypoint (WebRTC signaling + health)."""

from __future__ import annotations

import logging
from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import json
import re
from pathlib import Path
import numpy as np

from inference_ws import inference_endpoint
from recognition import FEATURE_DIM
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


class SaveSampleRequest(BaseModel):
    sign_label: str
    signer_id: str
    frames: list[list[float]]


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
