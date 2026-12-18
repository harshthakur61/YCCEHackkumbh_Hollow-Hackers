"""CLI test script verifying M5/CPU model loading, <20ms inference speed, and seed=42 determinism."""

from __future__ import annotations

import argparse
import time
import numpy as np

from recognition import ContinuousISLRecognizer, FEATURE_DIM


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MED-04 recognition engine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    rec1 = ContinuousISLRecognizer(seed=args.seed)
    rec2 = ContinuousISLRecognizer(seed=args.seed)

    rng = np.random.default_rng(args.seed)
    window = rng.normal(0.0, 0.25, size=(30, FEATURE_DIM)).astype(np.float32)

    g1, c1, _, _ = rec1.infer_window(window)
    g2, c2, _, _ = rec2.infer_window(window)
    assert g1 == g2 and abs(c1 - c2) < 1e-6, "Non-deterministic output detected!"

    latencies = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        rec1.infer_window(window)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    print(f"Device: {rec1.device}")
    print(f"Vocab size: {len(rec1.vocab)}")
    print(f"Deterministic (seed={args.seed}): OK -> ({g1}, conf={c1:.4f})")
    print(f"Per-window latency: mean={mean_ms:.2f} ms, p95={p95_ms:.2f} ms")
    assert mean_ms < 20.0, f"Latency {mean_ms:.2f}ms exceeded 20ms budget"
    print("RECOGNITION_CLI_OK")


if __name__ == "__main__":
    main()
