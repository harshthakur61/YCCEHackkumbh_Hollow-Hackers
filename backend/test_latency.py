"""Per-stage latency replay benchmark over /ws/inference/{room_id} at 15 FPS.

Replays 3-sign chains built from held-out INCLUDE test-split .npy clips
(strictly per DATA POLICY: never uses backend/data/clinical/ or synthetic signs)
and saves per-stage mean / p50 / p95 statistics to JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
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
INCLUDE_DIR = ROOT_DIR / "backend" / "data" / "include"
DEFAULT_OUTPUT = ROOT_DIR / "evaluation" / "latency_baseline.json"


def load_include_test_clips(include_dir: Path, max_clips: int = 12) -> list[tuple[str, np.ndarray]]:
    """Load extracted INCLUDE test-split .npy clips from manifest_152.csv or manifest.csv."""
    manifest = include_dir / "manifest_152.csv"
    if not manifest.exists():
        manifest = include_dir / "manifest.csv"

    clips: list[tuple[str, np.ndarray]] = []
    if manifest.exists():
        with manifest.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("split", "").strip().lower() == "test":
                    npy_path = Path(row["npy_path"])
                    if not npy_path.is_absolute():
                        npy_path = ROOT_DIR / npy_path
                    if npy_path.exists():
                        arr = np.load(npy_path).astype(np.float32)
                        if len(arr) >= 12:
                            clips.append((row.get("label", "UNKNOWN").upper(), arr))
                        if len(clips) >= max_clips:
                            break
        return clips

    test_dir = include_dir / "test"
    if test_dir.exists():
        for npy_path in sorted(test_dir.rglob("*.npy")):
            clips.append((npy_path.parent.name.upper(), np.load(npy_path).astype(np.float32)))
            if len(clips) >= max_clips:
                break
    return clips


def summarize_stage(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def encode_binary_frame(frame_id: int, features: np.ndarray, t_ms: float, offset_ms: float) -> bytes:
    dim = int(features.shape[0])
    hdr = struct.pack(
        "<4sBBHI4d",
        b"MED4",
        1,
        1 if dim == 152 else 0,
        dim,
        frame_id,
        t_ms,
        t_ms,
        t_ms,
        offset_ms,
    )
    return hdr + features.astype("<f4").tobytes()


async def measure_clock_offset(ws: websockets.WebSocketClientProtocol, samples: int = 10) -> float:
    offsets: list[float] = []
    for i in range(samples):
        t_c_send = time.time() * 1000.0
        await ws.send(json.dumps({"type": "clock_sync", "seq": i + 1, "t_client_send": t_c_send}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "clock_sync_ack":
                t_c_recv = time.time() * 1000.0
                offset = ((msg["t_server_recv"] - t_c_send) + (msg["t_server_send"] - t_c_recv)) / 2.0
                offsets.append(offset)
                break
    return float(np.median(offsets))


async def run_replay(
    ws_base: str,
    clips: list[tuple[str, np.ndarray]],
    output_path: Path,
    use_binary: bool = False,
) -> None:
    room_id = "latency-eval"
    p_url = f"{ws_base}/ws/inference/{room_id}?role=patient"
    d_url = f"{ws_base}/ws/inference/{room_id}?role=doctor"

    stage_records: list[dict[str, float]] = []
    d2p_records: list[float] = []

    async with websockets.connect(d_url) as d_ws, websockets.connect(p_url) as p_ws:
        p_offset = await measure_clock_offset(p_ws)
        d_offset = await measure_clock_offset(d_ws)

        frame_id = 0
        interval_s = 1.0 / 15.0

        async def send_frame(feat: np.ndarray) -> float:
            nonlocal frame_id
            frame_id += 1
            now_ms = time.time() * 1000.0
            if use_binary:
                await p_ws.send(encode_binary_frame(frame_id, feat, now_ms, p_offset))
            else:
                await p_ws.send(
                    json.dumps(
                        {
                            "type": "landmarks",
                            "session_id": room_id,
                            "frame_id": frame_id,
                            "frame_timestamp": int(now_ms),
                            "sequence_number": frame_id,
                            "timestamps": {
                                "t_capture": now_ms,
                                "t_mp_done": now_ms,
                                "t_ws_send": now_ms,
                                "t_clock_offset_ms": p_offset,
                            },
                            "features": feat.tolist(),
                        }
                    )
                )
            _ = await p_ws.recv()
            return now_ms

        done_sending = asyncio.Event()

        async def collect_doctor() -> None:
            while True:
                timeout = 2.0 if done_sending.is_set() else 30.0
                try:
                    raw = await asyncio.wait_for(d_ws.recv(), timeout=timeout)
                except asyncio.TimeoutError:
                    if done_sending.is_set():
                        break
                    continue
                msg = json.loads(raw)
                if msg.get("type") != "isl_prediction":
                    continue
                t_recv = time.time() * 1000.0
                ts = msg.get("timestamps", {})
                if not ts:
                    continue
                c_off = float(ts.get("t_clock_offset_ms", p_offset))
                rec = {
                    "ws_up_ms": max(0.0, float(ts["t_ws_recv"]) - (float(ts["t_ws_send"]) + c_off)),
                    "model_ms": max(0.0, float(ts.get("t_model_end", 0)) - float(ts.get("t_model_start", 0))),
                    "clinical_ms": max(0.0, float(ts["t_clinical_done"]) - float(ts.get("t_gloss_emit", ts["t_clinical_done"]))),
                    "ws_down_ms": max(0.0, (t_recv + d_offset) - float(ts["t_clinical_done"])),
                    "total_e2e_ms": max(0.0, (t_recv + d_offset) - (float(ts["t_capture"]) + c_off)),
                }
                stage_records.append(rec)

        collector = asyncio.create_task(collect_doctor())

        # Group into 3-sign chains with interpolated transitions + end silence
        num_chains = max(1, len(clips) // 3)
        for c_idx in range(num_chains):
            chain = clips[c_idx * 3 : c_idx * 3 + 3]
            for j, (_, clip) in enumerate(chain):
                for row in clip:
                    await send_frame(row)
                    await asyncio.sleep(interval_s)
                if j < len(chain) - 1:
                    next_clip = chain[j + 1][1]
                    end_a, start_b = clip[-1], next_clip[0]
                    for alpha in np.linspace(0.0, 1.0, 6, dtype=np.float32):
                        await send_frame((1.0 - alpha) * end_a + alpha * start_b)
                        await asyncio.sleep(interval_s)

            # 10 zero/rest frames (~667 ms) to trigger phrase end
            rest_frame = np.zeros((int(chain[0][1].shape[1]),), dtype=np.float32)
            for _ in range(10):
                await send_frame(rest_frame)
                await asyncio.sleep(interval_s)

        done_sending.set()
        await collector

        # Measure D2P caption relay latency
        for idx in range(5):
            t_end = time.time() * 1000.0
            await d_ws.send(
                json.dumps(
                    {
                        "type": "doctor_caption",
                        "text": f"Take medicine in the morning ({idx}).",
                        "is_final": True,
                        "speech_end_ts": t_end,
                        "t_doctor_offset_ms": d_offset,
                        "timestamp": int(t_end),
                    }
                )
            )
            while True:
                msg = json.loads(await p_ws.recv())
                if msg.get("type") == "doctor_caption":
                    t_p_recv = time.time() * 1000.0
                    d2p_records.append(max(0.0, (t_p_recv + p_offset) - (t_end + d_offset)))
                    break

    summary = {
        "mode": "binary" if use_binary else "json",
        "num_chains": num_chains,
        "num_predictions": len(stage_records),
        "patient_clock_offset_ms": round(p_offset, 2),
        "doctor_clock_offset_ms": round(d_offset, 2),
        "stages": {
            "ws_up": summarize_stage([r["ws_up_ms"] for r in stage_records]),
            "model": summarize_stage([r["model_ms"] for r in stage_records]),
            "clinical": summarize_stage([r["clinical_ms"] for r in stage_records]),
            "ws_down": summarize_stage([r["ws_down_ms"] for r in stage_records]),
            "total_e2e_p2d": summarize_stage([r["total_e2e_ms"] for r in stage_records]),
            "d2p_caption": summarize_stage(d2p_records),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== Per-Stage Latency Replay ({summary['mode'].upper()}, 15 FPS INCLUDE test-split) ===")
    print(f"Predictions: {len(stage_records)} | P-Offset: {p_offset:.2f} ms | D-Offset: {d_offset:.2f} ms")
    print(f"{'Stage':<18} {'Mean (ms)':>10} {'P50 (ms)':>10} {'P95 (ms)':>10}")
    print("-" * 50)
    for name, st in summary["stages"].items():
        print(f"{name:<18} {st['mean_ms']:>10.2f} {st['p50_ms']:>10.2f} {st['p95_ms']:>10.2f}")
    print(f"\nSaved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MED-04 Per-Stage Latency Replay")
    parser.add_argument("--include-dir", type=Path, default=INCLUDE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-clips", type=int, default=12)
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--ws-url", type=str, default="")
    parser.add_argument("--binary", action="store_true")
    args = parser.parse_args()

    clips = load_include_test_clips(args.include_dir, max_clips=args.max_clips)
    if not clips:
        print(
            f"[BLOCKED] No extracted INCLUDE test-split .npy clips found under {args.include_dir}.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.ws_url:
        asyncio.run(run_replay(args.ws_url, clips, args.output, use_binary=args.binary))
        return

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--app-dir",
            str(ROOT_DIR / "backend"),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.2)
        asyncio.run(run_replay(f"ws://127.0.0.1:{args.port}", clips, args.output, use_binary=args.binary))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
