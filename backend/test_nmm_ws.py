"""Scripted end-to-end WebSocket ('MED5' binary) integration test for MED-04 NMM fusion."""

from __future__ import annotations

import asyncio
import json
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import websockets

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
INCLUDE_TEST_CLIPS = [
    ROOT_DIR / "backend/data/include/features_152/Pronouns/40. I/MVI_9920.npy",
    ROOT_DIR / "backend/data/include/features_152/Adjectives/98. sick/MVI_5170.npy",
]


def encode_med5_frame(frame_id: int, feat152: np.ndarray, nmm20: np.ndarray, t_ms: float) -> bytes:
    hdr = struct.pack(
        "<4sBBHHHI4d",
        b"MED5",
        2,
        1 | 2,
        152,
        20,
        0,
        frame_id,
        t_ms,
        t_ms,
        t_ms,
        0.0,
    )
    return hdr + feat152.astype("<f4").tobytes() + nmm20.astype("<f4").tobytes()


async def wait_health(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            await asyncio.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {url}")


async def replay_condition(ws_base: str, room_id: str, condition: str) -> dict:
    p_url = f"{ws_base}/ws/inference/{room_id}?role=patient"
    d_url = f"{ws_base}/ws/inference/{room_id}?role=doctor"
    clips = [np.load(p).astype(np.float32) for p in INCLUDE_TEST_CLIPS]

    async with websockets.connect(d_url) as d_ws, websockets.connect(p_url) as p_ws:
        await p_ws.send(
            json.dumps(
                {
                    "type": "nmm_calibration",
                    "mean": [0.0] * 19,
                    "std": [0.05] * 16 + [2.0, 2.0, 2.0],
                    "timestamp": int(time.time() * 1000),
                }
            )
        )
        # Consume ack
        _ = json.loads(await asyncio.wait_for(p_ws.recv(), timeout=5.0))

        frame_id = 0
        total_active = sum(len(c) for c in clips) + 5
        active_idx = 0

        def make_nmm(is_active: bool) -> np.ndarray:
            nonlocal active_idx
            vec = np.zeros((20,), dtype=np.float32)
            vec[19] = 1.0  # face_present
            if is_active:
                active_idx += 1
                if condition == "yn_question":
                    vec[0] = 0.13  # browInnerUp -> z = 2.6 sd
                elif condition == "negation":
                    vec[16] = 11.0 * np.sin((active_idx / max(1, total_active)) * 6.0 * np.pi)
            return vec

        for idx_c, clip in enumerate(clips):
            for row in clip:
                frame_id += 1
                t_ms = time.time() * 1000.0
                await p_ws.send(encode_med5_frame(frame_id, row, make_nmm(True), t_ms))
                _ = await asyncio.wait_for(p_ws.recv(), timeout=5.0)
                await asyncio.sleep(1.0 / 15.0)
            if idx_c < len(clips) - 1:
                for alpha in np.linspace(0.0, 1.0, 5, dtype=np.float32):
                    frame_id += 1
                    t_ms = time.time() * 1000.0
                    interp = (1.0 - alpha) * clips[idx_c][-1] + alpha * clips[idx_c + 1][0]
                    await p_ws.send(encode_med5_frame(frame_id, interp, make_nmm(True), t_ms))
                    _ = await asyncio.wait_for(p_ws.recv(), timeout=5.0)
                    await asyncio.sleep(1.0 / 15.0)

        # Send 12 idle frames (~800ms > END_SILENCE_MS) to finalize phrase
        rest = np.zeros((152,), dtype=np.float32)
        for _ in range(12):
            frame_id += 1
            t_ms = time.time() * 1000.0
            await p_ws.send(encode_med5_frame(frame_id, rest, make_nmm(False), t_ms))
            _ = await asyncio.wait_for(p_ws.recv(), timeout=5.0)
            await asyncio.sleep(1.0 / 15.0)

        while True:
            msg = json.loads(await asyncio.wait_for(d_ws.recv(), timeout=5.0))
            if msg.get("type") == "isl_prediction":
                return msg


async def run_all() -> None:
    port = 18011
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--app-dir", str(BACKEND_DIR), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        await wait_health(f"http://127.0.0.1:{port}/health")
        ws_base = f"ws://127.0.0.1:{port}"

        pred_stmt = await replay_condition(ws_base, "nmm-room-stmt", "statement")
        pred_yn = await replay_condition(ws_base, "nmm-room-yn", "yn_question")
        pred_neg = await replay_condition(ws_base, "nmm-room-neg", "negation")

        for name, p in [("statement", pred_stmt), ("yn_question", pred_yn), ("negation", pred_neg)]:
            t_nmm = float(p.get("timestamps", {}).get("t_nmm_ms", 0.0))
            assert p["face_quality"] == "ok", f"{name} face_quality={p.get('face_quality')}"
            assert t_nmm < 10.0, f"{name} NMM latency {t_nmm} ms >= 10 ms"
            assert p["latency_ms"] < 1500, f"{name} latency_ms={p['latency_ms']} >= 1500"
            assert p.get("statement_sentence"), f"{name} missing statement_sentence"

        assert pred_stmt["sentence"] == "I am sick.", f"Unexpected statement: {pred_stmt}"
        assert pred_stmt["nmm"] == [], f"Expected empty NMM on neutral statement: {pred_stmt['nmm']}"
        assert pred_yn["sentence"] == "Am I sick?", f"Unexpected yn_question: {pred_yn}"
        assert any(t["type"] == "yn_question" for t in pred_yn["nmm"]), f"Missing yn_question tag: {pred_yn}"
        assert pred_neg["sentence"] == "I am not sick.", f"Unexpected negation: {pred_neg}"
        assert any(t["type"] == "negation" for t in pred_neg["nmm"]), f"Missing negation tag: {pred_neg}"

        print(
            f"MED5_WS_NMM_REPLAY_OK | "
            f"stmt='{pred_stmt['sentence']}' ({pred_stmt['latency_ms']}ms) | "
            f"yn='{pred_yn['sentence']}' ({pred_yn['latency_ms']}ms, nmm={pred_yn['timestamps']['t_nmm_ms']}ms) | "
            f"neg='{pred_neg['sentence']}' ({pred_neg['latency_ms']}ms, nmm={pred_neg['timestamps']['t_nmm_ms']}ms)"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(run_all())
