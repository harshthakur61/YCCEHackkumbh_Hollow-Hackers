"""Persistent WebSocket endpoint (/ws/inference/{room_id}) for keypoint streaming and predictions."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from clinical import reconstruct_clinical_english
from confidence import gate_prediction
from recognition import ContinuousISLRecognizer

logger = logging.getLogger("med04.inference_ws")


@dataclass
class InferenceRoom:
    room_id: str
    peers: dict[str, WebSocket] = field(default_factory=dict)
    recognizer: ContinuousISLRecognizer = field(default_factory=ContinuousISLRecognizer)
    last_frame_id: int = 0
    last_frame_timestamps: dict[str, float] = field(default_factory=dict)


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


async def inference_endpoint(
    websocket: WebSocket,
    room_id: str,
    role: str = "patient",
) -> None:
    """Handle persistent keypoint streaming, non-blocking inference, and event broadcast."""
    peer_key = f"{role}-{id(websocket)}"
    room = await inference_hub.connect(room_id, peer_key, websocket)

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(
                    json.dumps({"type": "error", "message": "Invalid JSON"})
                )
                continue

            msg_type = data.get("type")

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

            if msg_type == "landmarks":
                t_ws_recv = time.time() * 1000.0
                raw_features = data.get("features")
                frame_ts = int(data.get("frame_timestamp", int(t_ws_recv)))
                seq_num = int(data.get("sequence_number", 0))
                frame_id = int(data.get("frame_id", seq_num))
                client_ts = data.get("timestamps")
                if not isinstance(client_ts, dict):
                    client_ts = {"t_ws_send": frame_ts}

                if not isinstance(raw_features, list):
                    continue

                features = [
                    float(x) if isinstance(x, (int, float)) else 0.0
                    for x in raw_features
                ]

                room.last_frame_id = frame_id
                room.last_frame_timestamps = {
                    **{k: float(v) for k, v in client_ts.items() if isinstance(v, (int, float))},
                    "t_ws_recv": t_ws_recv,
                }

                # Run PyTorch inference off the asyncio event loop
                try:
                    rec = await asyncio.to_thread(
                        room.recognizer.push_frame, features, frame_ts
                    )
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
                            "state": rec.state,
                            "motion_energy": round(rec.motion_energy, 4),
                            "active_glosses": rec.phrase_glosses,
                        }
                    )
                )

                if rec.state == "phrase_ready" and rec.phrase_glosses:
                    english = reconstruct_clinical_english(rec.phrase_glosses)
                    gated = gate_prediction(rec.confidence, english)
                    t_clinical_done = time.time() * 1000.0
                    latency_ms = max(0, int(t_clinical_done - rec.gesture_end_ts_ms))
                    timestamps = {
                        **room.last_frame_timestamps,
                        "t_model_start": rec.t_model_start,
                        "t_model_end": rec.t_model_end,
                        "t_gloss_emit": rec.t_gloss_emit,
                        "t_clinical_done": t_clinical_done,
                    }
                    prediction_payload = {
                        "type": "isl_prediction",
                        "frame_id": room.last_frame_id,
                        "timestamps": timestamps,
                        "glosses": rec.phrase_glosses,
                        "sentence": gated.sentence,
                        "confidence": round(rec.confidence, 3),
                        "status": gated.status,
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
                await websocket.send_text(json.dumps({"type": "recognizer_reset"}))

    except WebSocketDisconnect:
        inference_hub.disconnect(room_id, peer_key)
    except Exception as exc:
        logger.exception("Inference WS error in room %s: %s", room_id, exc)
        inference_hub.disconnect(room_id, peer_key)
