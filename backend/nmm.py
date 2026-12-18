"""Facial Non-Manual Marker (NMM) detector running in parallel with gloss recognition."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from config import (
    NMM_BROW_FURROW_Z,
    NMM_BROW_RAISE_Z,
    NMM_DIM,
    NMM_EMPHASIS_Z,
    NMM_MIN_DURATION_MS,
    NMM_MIN_SUSTAINED_FRAC,
    NMM_MIN_VALID_FRACTION,
    NMM_MIN_VALID_FRAMES,
    NMM_NOD_MIN_CROSSINGS,
    NMM_NOD_PITCH_DEG,
    NMM_POSSIBLE_CONF,
    NMM_SHAKE_MIN_CROSSINGS,
    NMM_SHAKE_YAW_DEG,
    NMM_STRONG_CONF,
    NMM_UNCALIBRATED_CAP,
)

POP_STATS_PATH = Path(__file__).resolve().parent / "models" / "nmm_population_stats.json"

# Indices in the 20-dim NMM vector
IDX_BROW_INNER_UP = 0
IDX_BROW_OUTER_L = 1
IDX_BROW_OUTER_R = 2
IDX_BROW_DOWN_L = 3
IDX_BROW_DOWN_R = 4
IDX_EYE_WIDE_L = 5
IDX_EYE_WIDE_R = 6
IDX_EYE_SQUINT_L = 7
IDX_EYE_SQUINT_R = 8
IDX_JAW_OPEN = 9
IDX_MOUTH_FROWN_L = 10
IDX_MOUTH_FROWN_R = 11
IDX_MOUTH_SMILE_L = 12
IDX_MOUTH_SMILE_R = 13
IDX_MOUTH_PUCKER = 14
IDX_CHEEK_PUFF = 15
IDX_YAW_DEG = 16
IDX_PITCH_DEG = 17
IDX_ROLL_DEG = 18
IDX_FACE_PRESENT = 19

WH_GLOSS_WORDS = {"WHO", "WHAT", "WHERE", "WHEN", "WHY", "WHICH", "HOWAREYOU"}
NEGATION_GLOSS_WORDS = {"NO", "NOT", "NEVER", "NONE", "NOTHING"}

DEFAULT_POP_MEAN = [0.05] * 16 + [0.0, 0.0, 0.0]
DEFAULT_POP_STD = [0.04] * 16 + [4.0, 4.0, 3.0]


@dataclass
class NmmTag:
    type: str  # yn_question | wh_question | negation | emphasis | affirmation
    confidence: float
    possible: bool
    evidence: str
    t_start: int
    t_end: int

    def to_dict(self) -> dict[str, object]:
        return {
            "type": self.type,
            "confidence": round(self.confidence, 3),
            "possible": self.possible,
            "evidence": self.evidence,
            "t_start": self.t_start,
            "t_end": self.t_end,
        }


@dataclass
class NmmFrameStats:
    face_quality: str  # "ok" | "unavailable" | "uncalibrated"
    brow_raise_z: float
    brow_furrow_z: float
    eye_wide_z: float
    jaw_open_z: float
    yaw_deg: float
    pitch_deg: float
    nmm_ms: float


def _count_oscillations(signal: np.ndarray, min_amp: float) -> tuple[int, float]:
    """Count mean-centered zero crossings with deadband and return (crossings, ptp_amp)."""
    if len(signal) < 4:
        return 0, 0.0
    centered = signal - float(np.mean(signal))
    amp = float(np.max(centered) - np.min(centered))
    if amp < min_amp:
        return 0, amp
    deadband = max(1.0, min_amp * 0.22)
    signs = np.where(centered > deadband, 1, np.where(centered < -deadband, -1, 0))
    nz = signs[signs != 0]
    if len(nz) < 2:
        return 0, amp
    crossings = int(np.sum(nz[1:] != nz[:-1]))
    return crossings, amp


def extract_span_summary(z_frames: np.ndarray, raw_valid: np.ndarray, dt_ms: float) -> dict[str, float]:
    """Compute span-level NMM statistics used by both rules and learned classifier."""
    brow_raise = np.maximum(
        z_frames[:, IDX_BROW_INNER_UP],
        0.5 * (z_frames[:, IDX_BROW_OUTER_L] + z_frames[:, IDX_BROW_OUTER_R]),
    )
    brow_furrow = 0.5 * (z_frames[:, IDX_BROW_DOWN_L] + z_frames[:, IDX_BROW_DOWN_R])
    eye_wide = 0.5 * (z_frames[:, IDX_EYE_WIDE_L] + z_frames[:, IDX_EYE_WIDE_R])
    jaw_open = z_frames[:, IDX_JAW_OPEN]
    frown = 0.5 * (z_frames[:, IDX_MOUTH_FROWN_L] + z_frames[:, IDX_MOUTH_FROWN_R])

    yaw_cross, yaw_amp = _count_oscillations(raw_valid[:, IDX_YAW_DEG], NMM_SHAKE_YAW_DEG)
    pitch_cross, pitch_amp = _count_oscillations(raw_valid[:, IDX_PITCH_DEG], NMM_NOD_PITCH_DEG)

    raise_mask = brow_raise >= NMM_BROW_RAISE_Z
    furrow_mask = brow_furrow >= NMM_BROW_FURROW_Z
    emph_mask = (
        (eye_wide >= NMM_EMPHASIS_Z)
        | (jaw_open >= NMM_EMPHASIS_Z + 0.8)
        | (brow_raise >= NMM_EMPHASIS_Z + 0.3)
    )

    return {
        "brow_raise_mean": float(np.mean(brow_raise)),
        "brow_raise_max": float(np.max(brow_raise)),
        "brow_raise_frac": float(np.mean(raise_mask)),
        "brow_raise_ms": float(np.sum(raise_mask) * dt_ms),
        "brow_furrow_mean": float(np.mean(brow_furrow)),
        "brow_furrow_max": float(np.max(brow_furrow)),
        "brow_furrow_frac": float(np.mean(furrow_mask)),
        "brow_furrow_ms": float(np.sum(furrow_mask) * dt_ms),
        "eye_wide_max": float(np.max(eye_wide)),
        "jaw_open_max": float(np.max(jaw_open)),
        "frown_mean": float(np.mean(frown)),
        "emph_ms": float(np.sum(emph_mask) * dt_ms),
        "yaw_crossings": float(yaw_cross),
        "yaw_amp": float(yaw_amp),
        "pitch_crossings": float(pitch_cross),
        "pitch_amp": float(pitch_amp),
        "mean_abs_roll": float(np.mean(np.abs(raw_valid[:, IDX_ROLL_DEG]))),
    }


class NmmDetector:
    """Rolling-span NMM detector with per-signer z-score calibration and safety gating."""

    def __init__(self, pop_stats_path: Path = POP_STATS_PATH) -> None:
        self.pop_mean, self.pop_std = self._load_population_stats(pop_stats_path)
        self.signer_mean: np.ndarray | None = None
        self.signer_std: np.ndarray | None = None
        self.calibrated: bool = False

        self.span_frames: list[np.ndarray] = []
        self.span_timestamps: list[int] = []
        self.latest_stats = NmmFrameStats("unavailable", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def _load_population_stats(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            m = np.asarray(data["mean"], dtype=np.float32)
            s = np.asarray(data["std"], dtype=np.float32)
            if m.shape == (19,) and s.shape == (19,):
                return m, np.maximum(s, 1e-3)
        return (
            np.asarray(DEFAULT_POP_MEAN, dtype=np.float32),
            np.asarray(DEFAULT_POP_STD, dtype=np.float32),
        )

    def set_calibration(self, mean: Sequence[float], std: Sequence[float]) -> None:
        m = np.asarray(mean, dtype=np.float32)
        s = np.asarray(std, dtype=np.float32)
        if m.shape != (19,) or s.shape != (19,):
            raise ValueError(f"Expected 19-dim calibration mean/std, got {m.shape}, {s.shape}")
        floors = np.array([0.02] * 16 + [1.5, 1.5, 1.5], dtype=np.float32)
        self.signer_mean = m
        self.signer_std = np.maximum(s, floors)
        self.calibrated = True

    def reset_span(self) -> None:
        self.span_frames.clear()
        self.span_timestamps.clear()

    def _active_baseline(self) -> tuple[np.ndarray, np.ndarray, str]:
        if self.calibrated and self.signer_mean is not None and self.signer_std is not None:
            return self.signer_mean, self.signer_std, "ok"
        return self.pop_mean, self.pop_std, "uncalibrated"

    def push_frame(
        self,
        nmm_features: Sequence[float] | None,
        timestamp_ms: int,
        collect: bool = True,
    ) -> NmmFrameStats:
        t0 = time.perf_counter()
        if nmm_features is None or len(nmm_features) != NMM_DIM:
            self.latest_stats = NmmFrameStats("unavailable", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return self.latest_stats

        arr = np.asarray(nmm_features, dtype=np.float32)
        if collect:
            self.span_frames.append(arr)
            self.span_timestamps.append(timestamp_ms)

        if arr[IDX_FACE_PRESENT] < 0.5:
            dt = (time.perf_counter() - t0) * 1000.0
            self.latest_stats = NmmFrameStats(
                "unavailable", 0.0, 0.0, 0.0, 0.0, float(arr[IDX_YAW_DEG]), float(arr[IDX_PITCH_DEG]), dt
            )
            return self.latest_stats

        mean, std, quality = self._active_baseline()
        z = (arr[:19] - mean) / std
        brow_raise_z = float(max(z[IDX_BROW_INNER_UP], 0.5 * (z[IDX_BROW_OUTER_L] + z[IDX_BROW_OUTER_R])))
        brow_furrow_z = float(0.5 * (z[IDX_BROW_DOWN_L] + z[IDX_BROW_DOWN_R]))
        eye_wide_z = float(0.5 * (z[IDX_EYE_WIDE_L] + z[IDX_EYE_WIDE_R]))
        jaw_open_z = float(z[IDX_JAW_OPEN])
        dt = (time.perf_counter() - t0) * 1000.0

        self.latest_stats = NmmFrameStats(
            face_quality=quality,
            brow_raise_z=round(brow_raise_z, 2),
            brow_furrow_z=round(brow_furrow_z, 2),
            eye_wide_z=round(eye_wide_z, 2),
            jaw_open_z=round(jaw_open_z, 2),
            yaw_deg=round(float(arr[IDX_YAW_DEG]), 1),
            pitch_deg=round(float(arr[IDX_PITCH_DEG]), 1),
            nmm_ms=round(dt, 3),
        )
        return self.latest_stats

    def evaluate_span(
        self,
        span_frames: Sequence[Sequence[float]] | np.ndarray,
        timestamps_ms: Sequence[int] | None = None,
        glosses: Sequence[str] = (),
    ) -> tuple[list[NmmTag], str]:
        """Evaluate a full span and return (nmm_tags, face_quality)."""
        if len(span_frames) == 0:
            return [], "unavailable"

        arr = np.asarray(span_frames, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != NMM_DIM:
            return [], "unavailable"

        valid_mask = arr[:, IDX_FACE_PRESENT] > 0.5
        n_valid = int(np.sum(valid_mask))
        if n_valid < NMM_MIN_VALID_FRAMES or (n_valid / len(arr)) < NMM_MIN_VALID_FRACTION:
            return [], "unavailable"

        mean, std, quality = self._active_baseline()
        valid_raw = arr[valid_mask]
        z_frames = (valid_raw[:, :19] - mean) / std

        t_start = int(timestamps_ms[0]) if timestamps_ms else 0
        t_end = int(timestamps_ms[-1]) if timestamps_ms else int(len(arr) * (1000.0 / 15.0))
        dt_ms = max(30.0, (t_end - t_start) / max(1, len(arr) - 1)) if len(arr) > 1 else 66.7

        stats = extract_span_summary(z_frames, valid_raw, dt_ms)
        tags: list[NmmTag] = []

        def cap_conf(c: float) -> float:
            c_clamped = float(min(0.98, max(0.0, c)))
            return min(c_clamped, NMM_UNCALIBRATED_CAP) if quality == "uncalibrated" else c_clamped

        gloss_set = {g.strip().upper() for g in glosses}
        has_wh_gloss = bool(gloss_set & WH_GLOSS_WORDS)
        has_neg_gloss = bool(gloss_set & NEGATION_GLOSS_WORDS)

        # 1. Wh-question (brow furrow/lowering + optional head tilt)
        furrow_ok = (
            stats["brow_furrow_max"] >= NMM_BROW_FURROW_Z
            and stats["brow_furrow_ms"] >= NMM_MIN_DURATION_MS
            and stats["brow_furrow_frac"] >= NMM_MIN_SUSTAINED_FRAC
        )
        if furrow_ok or has_wh_gloss:
            raw_conf = 0.52 + 0.16 * max(0.0, stats["brow_furrow_max"] - NMM_BROW_FURROW_Z) + 0.25 * stats["brow_furrow_frac"]
            if has_wh_gloss:
                raw_conf = max(raw_conf, 0.82)
            conf = cap_conf(raw_conf)
            if conf >= NMM_POSSIBLE_CONF:
                ev = f"brow furrow {stats['brow_furrow_max']:.1f} sd for {int(stats['brow_furrow_ms'])} ms"
                if has_wh_gloss:
                    ev = f"wh-gloss + {ev}"
                tags.append(
                    NmmTag(
                        type="wh_question",
                        confidence=conf,
                        possible=conf < NMM_STRONG_CONF,
                        evidence=ev,
                        t_start=t_start,
                        t_end=t_end,
                    )
                )

        # 2. Yes/No question (sustained brow raise; suppressed if wh_question detected)
        raise_ok = (
            stats["brow_raise_max"] >= NMM_BROW_RAISE_Z
            and stats["brow_raise_ms"] >= NMM_MIN_DURATION_MS
            and stats["brow_raise_frac"] >= NMM_MIN_SUSTAINED_FRAC
        )
        has_wh_tag = any(t.type == "wh_question" for t in tags)
        if raise_ok and not has_wh_tag and not has_wh_gloss:
            raw_conf = 0.50 + 0.16 * max(0.0, stats["brow_raise_max"] - NMM_BROW_RAISE_Z) + 0.28 * stats["brow_raise_frac"]
            conf = cap_conf(raw_conf)
            if conf >= NMM_POSSIBLE_CONF:
                tags.append(
                    NmmTag(
                        type="yn_question",
                        confidence=conf,
                        possible=conf < NMM_STRONG_CONF,
                        evidence=f"brow raise {stats['brow_raise_max']:.1f} sd for {int(stats['brow_raise_ms'])} ms",
                        t_start=t_start,
                        t_end=t_end,
                    )
                )

        # 3. Negation (head yaw oscillation +/- frown/furrow)
        shake_ok = stats["yaw_crossings"] >= NMM_SHAKE_MIN_CROSSINGS and stats["yaw_amp"] >= NMM_SHAKE_YAW_DEG
        if shake_ok or has_neg_gloss:
            raw_conf = 0.55 + 0.025 * max(0.0, stats["yaw_amp"] - NMM_SHAKE_YAW_DEG) + 0.08 * min(3.0, stats["yaw_crossings"] - 1)
            if stats["brow_furrow_max"] >= 0.8 or stats["frown_mean"] >= 0.8:
                raw_conf += 0.08
            if has_neg_gloss:
                raw_conf = max(raw_conf, 0.85)
            conf = cap_conf(raw_conf)
            if conf >= NMM_POSSIBLE_CONF:
                ev = f"head shake {stats['yaw_amp']:.1f} deg ({int(stats['yaw_crossings'])} crossings)"
                if has_neg_gloss:
                    ev = f"negation gloss + {ev}"
                tags.append(
                    NmmTag(
                        type="negation",
                        confidence=conf,
                        possible=conf < NMM_STRONG_CONF,
                        evidence=ev,
                        t_start=t_start,
                        t_end=t_end,
                    )
                )

        # 4. Affirmation (vertical head nod, only if not shaking/negated)
        nod_ok = stats["pitch_crossings"] >= NMM_NOD_MIN_CROSSINGS and stats["pitch_amp"] >= NMM_NOD_PITCH_DEG
        if nod_ok and not shake_ok:
            conf = cap_conf(0.50 + 0.02 * max(0.0, stats["pitch_amp"] - NMM_NOD_PITCH_DEG) + 0.08 * min(3.0, stats["pitch_crossings"] - 1))
            if conf >= NMM_POSSIBLE_CONF:
                tags.append(
                    NmmTag(
                        type="affirmation",
                        confidence=conf,
                        possible=conf < NMM_STRONG_CONF,
                        evidence=f"head nod {stats['pitch_amp']:.1f} deg ({int(stats['pitch_crossings'])} crossings)",
                        t_start=t_start,
                        t_end=t_end,
                    )
                )

        # 5. Emphasis (strong eye widening, jaw open, or intense brow raise)
        if stats["emph_ms"] >= 350.0:
            peak_emph = max(stats["eye_wide_max"], stats["jaw_open_max"], stats["brow_raise_max"])
            conf = cap_conf(0.50 + 0.14 * max(0.0, peak_emph - NMM_EMPHASIS_Z))
            if conf >= NMM_POSSIBLE_CONF:
                tags.append(
                    NmmTag(
                        type="emphasis",
                        confidence=conf,
                        possible=conf < NMM_STRONG_CONF,
                        evidence=f"facial emphasis {peak_emph:.1f} sd for {int(stats['emph_ms'])} ms",
                        t_start=t_start,
                        t_end=t_end,
                    )
                )

        return tags, quality

    def finalize_span(self, glosses: Sequence[str] = ()) -> tuple[list[NmmTag], str, float]:
        """Finalize active span and reset buffer, returning (tags, face_quality, nmm_ms)."""
        t0 = time.perf_counter()
        tags, quality = self.evaluate_span(self.span_frames, self.span_timestamps, glosses=glosses)
        self.reset_span()
        dt = (time.perf_counter() - t0) * 1000.0
        return tags, quality, round(dt, 3)
