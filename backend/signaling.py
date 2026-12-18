"""Room-based WebSocket signaling server for 2-peer WebRTC calls."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger("med04.signaling")


@dataclass
class PeerConnection:
    peer_id: str
    role: str
    websocket: WebSocket


@dataclass
class Room:
    room_id: str
    peers: dict[str, PeerConnection] = field(default_factory=dict)


class RoomManager:
    """In-memory room registry for WebRTC signaling."""

    def __init__(self) -> None:
        self.rooms: dict[str, Room] = {}

    def get_or_create_room(self, room_id: str) -> Room:
        if room_id not in self.rooms:
            self.rooms[room_id] = Room(room_id=room_id)
        return self.rooms[room_id]

    async def connect(
        self, room_id: str, peer_id: str, role: str, websocket: WebSocket
    ) -> Room:
        await websocket.accept()
        room = self.get_or_create_room(room_id)

        # Replace any stale connection with the same peer_id or same role
        # so page refreshes on a laptop cleanly re-join the room.
        stale_ids = [
            pid
            for pid, peer in room.peers.items()
            if pid == peer_id or (role in ("patient", "doctor") and peer.role == role)
        ]
        for sid in stale_ids:
            old_peer = room.peers.pop(sid)
            try:
                await old_peer.websocket.close(code=4000, reason="Replaced by new session")
            except Exception:
                pass

        room.peers[peer_id] = PeerConnection(
            peer_id=peer_id, role=role, websocket=websocket
        )
        logger.info("Peer %s (%s) joined room %s", peer_id, role, room_id)

        await self._send_room_state(room, peer_id)
        await self._broadcast(
            room,
            {
                "type": "peer_joined",
                "peerId": peer_id,
                "role": role,
                "peers": [
                    {"peerId": p.peer_id, "role": p.role} for p in room.peers.values()
                ],
            },
            exclude_peer_id=peer_id,
        )
        return room

    async def disconnect(self, room_id: str, peer_id: str) -> None:
        room = self.rooms.get(room_id)
        if not room:
            return

        removed = room.peers.pop(peer_id, None)
        if removed:
            logger.info("Peer %s (%s) left room %s", peer_id, removed.role, room_id)
            await self._broadcast(
                room,
                {
                    "type": "peer_left",
                    "peerId": peer_id,
                    "role": removed.role,
                    "peers": [
                        {"peerId": p.peer_id, "role": p.role}
                        for p in room.peers.values()
                    ],
                },
                exclude_peer_id=peer_id,
            )

        if not room.peers:
            self.rooms.pop(room_id, None)
            logger.info("Room %s closed (empty)", room_id)

    async def relay(
        self, room_id: str, sender_id: str, message: dict[str, Any]
    ) -> None:
        room = self.rooms.get(room_id)
        if not room:
            return

        sender = room.peers.get(sender_id)
        payload = {
            **message,
            "fromPeerId": sender_id,
            "fromRole": sender.role if sender else "unknown",
        }
        target_id = message.get("targetPeerId")
        if target_id and target_id in room.peers:
            await self._safe_send(room.peers[target_id].websocket, payload)
        else:
            await self._broadcast(room, payload, exclude_peer_id=sender_id)

    async def _send_room_state(self, room: Room, peer_id: str) -> None:
        peer = room.peers.get(peer_id)
        if not peer:
            return
        await self._safe_send(
            peer.websocket,
            {
                "type": "room_state",
                "roomId": room.room_id,
                "selfPeerId": peer_id,
                "peers": [
                    {"peerId": p.peer_id, "role": p.role} for p in room.peers.values()
                ],
            },
        )

    async def _broadcast(
        self, room: Room, payload: dict[str, Any], exclude_peer_id: str | None = None
    ) -> None:
        for pid, peer in list(room.peers.items()):
            if pid == exclude_peer_id:
                continue
            await self._safe_send(peer.websocket, payload)

    async def _safe_send(self, websocket: WebSocket, payload: dict[str, Any]) -> None:
        try:
            await websocket.send_text(json.dumps(payload))
        except Exception as exc:
            logger.warning("Failed to send signaling message: %s", exc)


room_manager = RoomManager()


async def signaling_endpoint(
    websocket: WebSocket,
    room_id: str,
    role: str = "guest",
    peer_id: str = "",
) -> None:
    """Handle WebSocket signaling lifecycle for a peer in a room."""
    resolved_peer_id = peer_id or f"{role}-{id(websocket)}"
    await room_manager.connect(room_id, resolved_peer_id, role, websocket)

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(
                    json.dumps({"type": "error", "message": "Invalid JSON payload"})
                )
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await websocket.send_text(
                    json.dumps({"type": "pong", "ts": data.get("ts")})
                )
                continue

            if msg_type in ("offer", "answer", "ice-candidate", "event", "chat"):
                await room_manager.relay(room_id, resolved_peer_id, data)
            else:
                await room_manager.relay(room_id, resolved_peer_id, data)
    except WebSocketDisconnect:
        await room_manager.disconnect(room_id, resolved_peer_id)
    except Exception as exc:
        logger.exception("Signaling error in room %s: %s", room_id, exc)
        await room_manager.disconnect(room_id, resolved_peer_id)
