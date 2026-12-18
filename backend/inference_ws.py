"""Persistent WebSocket endpoint (/ws/inference/{room_id}) for keypoint streaming and predictions."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from clinical import reconstruct_clinical_english
from confidence import gate_prediction
from nmm import NmmDetector
from recognition import ContinuousISLRecognizer

logger = logging.getLogger("med04.inference_ws")


@dataclass
class InferenceRoom:
    room_id: str
    peers: dict[str, WebSocket] = field(default_factory=dict)
    recognizer: ContinuousISLRecognizer = field(default_factory=ContinuousISLRecognizer)
    nmm_detector: NmmDetector = field(default_factory=NmmDetector)
    last_frame_id: int = 0
    last_frame_timestamps: dict[str, float] = field(default_factory=dict)
    last_broadcast_glosses: list[str] = field(default_factory=list)


class InferenceHub:
    """In-memory room registry for /ws/inference/{room_id}."""

    def __init__(self) -> None:
        self.rooms: dict[str, InferenceRoom] = {}

    def get_room(self, room_id: str) -> InferenceRoom:
        if room_id not in self.rooms:
            self.rooms[room_id] = InferenceRoom(room_id=room_id)
        return self.rooms[room_id]

    async def connect(self, room_id: str, peer_key: str, websocket: WebSocket) -> InferenceRoom:
        await websocket.accept()
        room = self.get_room(room_id)
        old = room.peers.pop(peer_key, None)
        if old is not None:
            try:
                await old.close(code=4000, reason="Replaced by new inference connection")
            except Exception:
                pass
        room.peers[peer_key] = websocket
        logger.info("Inference peer %s connected to room %s", peer_key, room_id)
        return room

    def disconnect(self, room_id: str, peer_key: str) -> None:
        room = self.rooms.get(room_id)
        if not room:
            return
        room.peers.pop(peer_key, None)
        if not room.peers:
            self.rooms.pop(room_id, None)
            logger.info("Inference room %s closed", room_id)

    async def broadcast(self, room_id: str, payload: dict[str, Any]) -> None:
        room = self.rooms.get(room_id)
        if not room:
            return
        encoded = json.dumps(payload)
        for peer_key, ws in list(room.peers.items()):
            try:
                await ws.send_text(encoded)
            except Exception as exc:
                logger.warning("Failed to send to %s: %s", peer_key, exc)


inference_hub = InferenceHub()


BINARY_HEADER_FMT = "<4sBBHI4d"
BINARY_HEADER_SIZE = struct.calcsize(BINARY_HEADER_FMT)  # 44 bytes (MED4)
MED5_HEADER_FMT = "<4sBBHHHI4d"
MED5_HEADER_SIZE = struct.calcsize(MED5_HEADER_FMT)  # 48 bytes (MED5)


def parse_binary_landmarks(
    payload: bytes,
) -> tuple[int, int, dict[str, float], list[float], list[float]]:
    """Parse 'MED5' (48-byte header + features + NMM) or 'MED4' (44-byte header + features)."""
    if len(payload) < 4:
        raise ValueError(f"Binary frame too short: {len(payload)} bytes")
    magic = payload[:4]

    if magic == b"MED5":
        if len(payload) < MED5_HEADER_SIZE:
            raise ValueError(f"MED5 frame too short: {len(payload)} bytes")
        _, version, _flags, feature_dim, nmm_dim, _res, frame_id, t_cap, t_mp, t_send, t_off = struct.unpack(
            MED5_HEADER_FMT, payload[:MED5_HEADER_SIZE]
        )
        if version != 2:
            raise ValueError(f"Invalid MED5 version={version}")
        expected_bytes = MED5_HEADER_SIZE + (feature_dim + nmm_dim) * 4
        if len(payload) != expected_bytes:
            raise ValueError(
                f"MED5 byte length mismatch: expected {expected_bytes}, got {len(payload)}"
            )
        feat_arr = np.frombuffer(payload, dtype="<f4", offset=MED5_HEADER_SIZE, count=feature_dim)
        features = [float(x) if np.isfinite(x) else 0.0 for x in feat_arr]
        nmm_features: list[float] = []
        if nmm_dim > 0:
            nmm_arr = np.frombuffer(
                payload,
                dtype="<f4",
                offset=MED5_HEADER_SIZE + feature_dim * 4,
                count=nmm_dim,
            )
            nmm_features = [float(x) if np.isfinite(x) else 0.0 for x in nmm_arr]
        timestamps = {
            "t_capture": float(t_cap),
            "t_mp_done": float(t_mp),
            "t_ws_send": float(t_send),
            "t_clock_offset_ms": float(t_off),
        }
        return frame_id, feature_dim, timestamps, features, nmm_features

    if len(payload) < BINARY_HEADER_SIZE:
        raise ValueError(f"Binary frame too short: {len(payload)} bytes")
    magic, version, _flags, feature_dim, frame_id, t_cap, t_mp, t_send, t_off = struct.unpack(
        BINARY_HEADER_FMT, payload[:BINARY_HEADER_SIZE]
    )
    if magic != b"MED4" or version != 1:
        raise ValueError(f"Invalid binary header magic={magic!r} version={version}")
    expected_bytes = BINARY_HEADER_SIZE + feature_dim * 4
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Binary feature byte length mismatch: expected {expected_bytes}, got {len(payload)}"
        )
    arr = np.frombuffer(payload, dtype="<f4", offset=BINARY_HEADER_SIZE, count=feature_dim)
    features = [float(x) if np.isfinite(x) else 0.0 for x in arr]
    timestamps = {
        "t_capture": float(t_cap),
        "t_mp_done": float(t_mp),
        "t_ws_send": float(t_send),
        "t_clock_offset_ms": float(t_off),
    }
    return frame_id, feature_dim, timestamps, features, []


async def inference_endpoint(
    websocket: WebSocket,
    room_id: str,
    role: str = "patient",
) -> None:
    """Handle persistent keypoint streaming (binary & JSON), inference, and broadcast."""
    peer_key = f"{role}-{id(websocket)}"
    room = await inference_hub.connect(room_id, peer_key, websocket)

    try:
        while True:
            ws_msg = await websocket.receive()
            if ws_msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()

            if ws_msg.get("bytes") is not None:
                t_ws_recv = time.time() * 1000.0
                try:
                    frame_id, feature_dim, client_ts, features, nmm_features = parse_binary_landmarks(
                        ws_msg["bytes"]
                    )
                except Exception as exc:
                    await websocket.send_text(
                        json.dumps({"type": "error", "message": f"Invalid binary frame: {exc}"})
                    )
                    continue
                frame_ts = int(client_ts.get("t_ws_send", t_ws_recv))
                seq_num = frame_id
                msg_type = "landmarks"
                data: dict[str, Any] = {}
            elif ws_msg.get("text") is not None:
                try:
                    data = json.loads(ws_msg["text"])
                except json.JSONDecodeError:
                    await websocket.send_text(
                        json.dumps({"type": "error", "message": "Invalid JSON"})
                    )
                    continue
                msg_type = data.get("type")
                t_ws_recv = time.time() * 1000.0
                frame_ts = int(data.get("frame_timestamp", int(t_ws_recv)))
                seq_num = int(data.get("sequence_number", 0))
                frame_id = int(data.get("frame_id", seq_num))
                raw_ts = data.get("timestamps")
                client_ts = (
                    {k: float(v) for k, v in raw_ts.items() if isinstance(v, (int, float))}
                    if isinstance(raw_ts, dict)
                    else {"t_ws_send": float(frame_ts)}
                )
                raw_features = data.get("features") if msg_type == "landmarks" else None
                features = (
                    [float(x) if isinstance(x, (int, float)) else 0.0 for x in raw_features]
                    if isinstance(raw_features, list)
                    else []
                )
                raw_nmm = data.get("nmm_features") if msg_type == "landmarks" else None
                nmm_features = (
                    [float(x) if isinstance(x, (int, float)) else 0.0 for x in raw_nmm]
                    if isinstance(raw_nmm, list)
                    else []
                )
                feature_dim = len(features)
            else:
                continue

            if msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong", "ts": data.get("ts")}))
                continue

            if msg_type == "clock_sync":
                t_server_recv = time.time() * 1000.0
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "clock_sync_ack",
                            "seq": data.get("seq", 0),
                            "t_client_send": data.get("t_client_send", 0),
                            "t_server_recv": t_server_recv,
                            "t_server_send": time.time() * 1000.0,
                        }
                    )
                )
                continue

            if msg_type == "nmm_calibration":
                mean = data.get("mean")
                std = data.get("std")
                if isinstance(mean, list) and isinstance(std, list):
                    try:
                        room.nmm_detector.set_calibration(mean, std)
                        await websocket.send_text(json.dumps({"type": "nmm_calibration_ack", "status": "ok"}))
                    except Exception as exc:
                        await websocket.send_text(json.dumps({"type": "error", "message": f"Invalid calibration: {exc}"}))
                continue

            if msg_type == "landmarks":
                if not features:
                    continue

                expected_dim = getattr(room.recognizer, "input_dim", 152)
                if feature_dim != expected_dim:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "error",
                                "message": f"Feature dim mismatch: model expects {expected_dim}, got {feature_dim}",
                            }
                        )
                    )
                    continue
                if nmm_features and len(nmm_features) != 20:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "error",
                                "message": f"NMM dim mismatch: expected 20, got {len(nmm_features)}",
                            }
                        )
                    )
                    continue

                room.last_frame_id = frame_id
                room.last_frame_timestamps = {
                    **client_ts,
                    "t_ws_recv": t_ws_recv,
                }

                def _process_frame():
                    r = room.recognizer.push_frame(features, frame_ts)
                    collect_nmm = r.state != "no_sign" or bool(r.phrase_glosses)
                    n_stats = room.nmm_detector.push_frame(nmm_features, frame_ts, collect=collect_nmm)
                    return r, n_stats

                # Run PyTorch + NMM processing off the asyncio event loop
                try:
                    rec, nmm_stats = await asyncio.to_thread(_process_frame)
                except Exception as exc:
                    logger.warning("Skipping malformed landmark frame: %s", exc)
                    continue

                now_ms = int(time.time() * 1000)
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "landmark_ack",
                            "frame_id": frame_id,
                            "sequence_number": seq_num,
                            "frame_timestamp": frame_ts,
                            "server_timestamp": now_ms,
                            "inference_ms": round(rec.inference_ms, 2),
                            "nmm_ms": nmm_stats.nmm_ms,
                            "face_quality": nmm_stats.face_quality,
                            "nmm_zscores": {
                                "browRaise": nmm_stats.brow_raise_z,
                                "browFurrow": nmm_stats.brow_furrow_z,
                                "eyeWide": nmm_stats.eye_wide_z,
                                "jawOpen": nmm_stats.jaw_open_z,
                                "yawDeg": nmm_stats.yaw_deg,
                                "pitchDeg": nmm_stats.pitch_deg,
                            },
                            "state": rec.state,
                            "motion_energy": round(rec.motion_energy, 4),
                            "active_glosses": rec.phrase_glosses,
                        }
                    )
                )

                if rec.phrase_glosses != room.last_broadcast_glosses:
                    room.last_broadcast_glosses = list(rec.phrase_glosses)
                    await inference_hub.broadcast(
                        room_id,
                        {
                            "type": "partial_glosses",
                            "glosses": room.last_broadcast_glosses,
                        },
                    )

                if rec.state == "phrase_ready" and rec.phrase_glosses:
                    nmm_tags, face_quality, nmm_fin_ms = await asyncio.to_thread(
                        room.nmm_detector.finalize_span, rec.phrase_glosses
                    )
                    statement_sentence = reconstruct_clinical_english(rec.phrase_glosses, nmm=None)
                    fused_sentence = reconstruct_clinical_english(rec.phrase_glosses, nmm=nmm_tags)
                    gated = gate_prediction(rec.confidence, fused_sentence, nmm_tags=nmm_tags)
                    t_clinical_done = time.time() * 1000.0
                    latency_ms = max(0, int(t_clinical_done - rec.gesture_end_ts_ms))
                    timestamps = {
                        **room.last_frame_timestamps,
                        "t_model_start": rec.t_model_start,
                        "t_model_end": rec.t_model_end,
                        "t_nmm_ms": round(nmm_stats.nmm_ms + nmm_fin_ms, 3),
                        "t_gloss_emit": rec.t_gloss_emit,
                        "t_clinical_done": t_clinical_done,
                    }
                    prediction_payload = {
                        "type": "isl_prediction",
                        "frame_id": room.last_frame_id,
                        "timestamps": timestamps,
                        "glosses": rec.phrase_glosses,
                        "raw_glosses": rec.phrase_glosses,
                        "statement_sentence": statement_sentence,
                        "sentence": gated.sentence,
                        "confidence": round(gated.effective_confidence, 3),
                        "status": gated.status,
                        "nmm": [t.to_dict() for t in nmm_tags],
                        "face_quality": face_quality,
                        "latency_ms": latency_ms,
                        "timestamp": int(t_clinical_done),
                    }
                    await inference_hub.broadcast(room_id, prediction_payload)

            elif msg_type == "doctor_caption":
                t_ws_recv = time.time() * 1000.0
                enriched = {
                    **data,
                    "t_server_recv": t_ws_recv,
                    "t_server_send": time.time() * 1000.0,
                }
                await inference_hub.broadcast(room_id, enriched)

            elif msg_type == "prediction_feedback":
                await inference_hub.broadcast(room_id, data)

            elif msg_type == "reset_recognizer":
                room.recognizer.reset()
                room.nmm_detector.reset_span()
                await websocket.send_text(json.dumps({"type": "recognizer_reset"}))

    except WebSocketDisconnect:
        inference_hub.disconnect(room_id, peer_key)
    except Exception as exc:
        logger.exception("Inference WS error in room %s: %s", room_id, exc)
        inference_hub.disconnect(room_id, peer_key)
