"""M5-optimized continuous ISL temporal recognition engine."""

from __future__ import annotations

import json
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

FEATURE_DIM = 152  # 42*3 hands (126) + 6*3 upper pose (18) + 8 facial markers
MODELS_DIR = Path(__file__).resolve().parent / "models"
CLINICAL_MODEL_PATH = MODELS_DIR / "clinical_gru.pt"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"
DEFAULT_MODEL_PATH = MODELS_DIR / "isl_temporal.pt"
VOCAB_PATH = Path(__file__).resolve().parent.parent / "assets" / "clinical_vocabulary.json"


def set_deterministic_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_gloss_vocabulary() -> list[str]:
    if VOCAB_PATH.exists():
        data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        vocab = data.get("gloss_vocabulary", [])
        if vocab:
            return [str(g).upper() for g in vocab]
    return ["NO_SIGN", "STOMACH", "PAIN", "FEVER", "HEAD", "COUGH", "HELP"]


def select_device(prefer_mps: bool = True) -> torch.device:
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ClinicalGRUModel(nn.Module):
    """Lightweight 2-layer GRU + LayerNorm classifier for <15ms M5 inference."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
        num_classes: int = 36,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, input_dim)
        h = self.proj(x)
        seq_out, _ = self.gru(h)
        mean_pool = seq_out.mean(dim=1)
        max_pool = seq_out.max(dim=1).values
        feat = self.drop(self.norm(torch.cat([mean_pool, max_pool], dim=-1)))
        return self.head(feat)


@dataclass
class RecognitionOutput:
    state: str  # "no_sign" | "signing" | "phrase_ready"
    gloss: str
    confidence: float
    phrase_glosses: list[str]
    inference_ms: float
    motion_energy: float
    gesture_end_ts_ms: int
    t_model_start: float | None = None
    t_model_end: float | None = None
    t_gloss_emit: float | None = None


class ContinuousISLRecognizer:
    """Rolling-buffer continuous ISL recognizer with EMA smoothing & 1.2s gloss debouncing."""

    def __init__(
        self,
        seed: int = 42,
        window_size: int = 30,
        buffer_capacity: int = 45,
        motion_active_threshold: float = 0.015,
        min_sign_frames: int = 8,
        pause_frames_to_emit: int = 6,
        gloss_cooldown_ms: int = 1200,
        ema_alpha: float = 0.55,
        model_path: Path = CLINICAL_MODEL_PATH,
        label_map_path: Path = LABEL_MAP_PATH,
    ) -> None:
        set_deterministic_seed(seed)
        self.device = select_device(prefer_mps=True)
        self.window_size = window_size
        self.motion_active_threshold = motion_active_threshold
        self.min_sign_frames = min_sign_frames
        self.pause_frames_to_emit = pause_frames_to_emit
        self.gloss_cooldown_ms = gloss_cooldown_ms
        self.ema_alpha = ema_alpha
        self.checkpoint_loaded = False

        if model_path.exists() and label_map_path.exists():
            label_data = json.loads(label_map_path.read_text(encoding="utf-8"))
            self.vocab = [str(g).upper() for g in label_data["id_to_label"]]
            ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
            self.window_size = int(ckpt.get("seq_len", window_size))
            self.model = ClinicalGRUModel(
                input_dim=int(ckpt.get("feature_dim", FEATURE_DIM)),
                hidden_size=int(ckpt.get("hidden_size", 128)),
                num_layers=int(ckpt.get("num_layers", 2)),
                dropout=float(ckpt.get("dropout", 0.25)),
                num_classes=int(ckpt.get("num_classes", len(self.vocab))),
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.checkpoint_loaded = True
        else:
            self.vocab = load_gloss_vocabulary()
            self.model = ClinicalGRUModel(
                input_dim=FEATURE_DIM,
                hidden_size=128,
                num_layers=2,
                dropout=0.25,
                num_classes=len(self.vocab),
            ).to(self.device)
            if DEFAULT_MODEL_PATH.exists():
                state = torch.load(DEFAULT_MODEL_PATH, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state)
                self.checkpoint_loaded = True

        self.model.eval()

        # Warm up once on target device so first live frame avoids cold-start spike
        with torch.no_grad():
            dummy = torch.zeros((1, self.window_size, FEATURE_DIM), device=self.device)
            _ = self.model(dummy)

        self.buffer: deque[np.ndarray] = deque(maxlen=buffer_capacity)
        self.prob_history: deque[np.ndarray] = deque(maxlen=3)
        self.active_frames: int = 0
        self.idle_frames: int = 0
        self.phrase_glosses: list[str] = []
        self.phrase_confidences: list[float] = []
        self.last_emitted_gloss: str | None = None
        self.last_gloss_time_ms: dict[str, int] = {}
        self.last_t_model_start: float | None = None
        self.last_t_model_end: float | None = None
        self.last_t_gloss_emit: float | None = None

    def reset(self) -> None:
        self.buffer.clear()
        self.prob_history.clear()
        self.active_frames = 0
        self.idle_frames = 0
        self.phrase_glosses.clear()
        self.phrase_confidences.clear()
        self.last_emitted_gloss = None
        self.last_gloss_time_ms.clear()
        self.last_t_model_start = None
        self.last_t_model_end = None
        self.last_t_gloss_emit = None

    def _compute_motion_energy(self, prev_feat: np.ndarray, curr_feat: np.ndarray) -> float:
        delta = curr_feat[:144] - prev_feat[:144]
        return float(np.sqrt(np.mean(delta * delta)))

    def _hands_present(self, feat: np.ndarray) -> bool:
        return float(np.abs(feat[:126]).sum()) > 1e-4

    def _smooth_probabilities(self, probs: np.ndarray) -> np.ndarray:
        """Exponential moving average over the last 3 inference windows."""
        self.prob_history.append(probs)
        ema = self.prob_history[0].copy()
        for p in list(self.prob_history)[1:]:
            ema = self.ema_alpha * p + (1.0 - self.ema_alpha) * ema
        return ema

    def infer_window(
        self,
        window: Sequence[np.ndarray] | np.ndarray,
        apply_smoothing: bool = False,
    ) -> tuple[str, float, float, list[tuple[str, float]]]:
        """Run single-window (1, 30, feature_dim) inference and return (top_gloss, conf, latency_ms, top3)."""
        arr = np.asarray(window, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
            raise ValueError(f"Expected (T, {FEATURE_DIM}) window, got {arr.shape}")

        if arr.shape[0] < self.window_size:
            pad = np.repeat(arr[-1:, :], self.window_size - arr.shape[0], axis=0)
            arr = np.concatenate([arr, pad], axis=0)
        elif arr.shape[0] > self.window_size:
            arr = arr[-self.window_size :]

        t_start_wall = time.time() * 1000.0
        t0 = time.perf_counter()
        with torch.no_grad():
            tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)  # (1, 30, 152)
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        t_end_wall = time.time() * 1000.0
        self.last_t_model_start = t_start_wall
        self.last_t_model_end = t_end_wall

        if apply_smoothing:
            probs = self._smooth_probabilities(probs)

        top_indices = np.argsort(probs)[::-1][:3]
        top3 = [(self.vocab[int(i)], float(probs[int(i)])) for i in top_indices]
        return top3[0][0], top3[0][1], latency_ms, top3

    def push_frame(self, features: Sequence[float], frame_timestamp_ms: int) -> RecognitionOutput:
        """Process one incoming 152-dim normalized feature frame."""
        feat = np.asarray(features, dtype=np.float32)
        if feat.shape != (FEATURE_DIM,):
            raise ValueError(f"Expected {FEATURE_DIM} features, got {feat.shape}")

        motion = (
            self._compute_motion_energy(self.buffer[-1], feat)
            if len(self.buffer) > 0
            else 0.0
        )
        self.buffer.append(feat)

        hands_visible = self._hands_present(feat)
        if not hands_visible:
            self.idle_frames += 1
            if self.phrase_glosses and self.idle_frames >= self.pause_frames_to_emit:
                return self._flush_phrase(frame_timestamp_ms, motion)
            return RecognitionOutput(
                state="no_sign",
                gloss="NO_SIGN",
                confidence=1.0,
                phrase_glosses=list(self.phrase_glosses),
                inference_ms=0.0,
                motion_energy=motion,
                gesture_end_ts_ms=frame_timestamp_ms,
            )

        if motion >= self.motion_active_threshold:
            self.active_frames += 1
            self.idle_frames = 0

            if self.active_frames >= self.window_size:
                gloss, conf, inf_ms, _ = self.infer_window(
                    list(self.buffer)[-self.window_size :], apply_smoothing=True
                )
                self._record_gloss(gloss, conf, frame_timestamp_ms)
                self.active_frames = 0
                if len(self.phrase_glosses) >= 5:
                    return self._flush_phrase(frame_timestamp_ms, motion, inf_ms)
                return RecognitionOutput(
                    state="no_sign" if gloss == "NO_SIGN" else "signing",
                    gloss=gloss,
                    confidence=conf,
                    phrase_glosses=list(self.phrase_glosses),
                    inference_ms=inf_ms,
                    motion_energy=motion,
                    gesture_end_ts_ms=frame_timestamp_ms,
                )

            return RecognitionOutput(
                state="signing",
                gloss=self.last_emitted_gloss or "NO_SIGN",
                confidence=0.0,
                phrase_glosses=list(self.phrase_glosses),
                inference_ms=0.0,
                motion_energy=motion,
                gesture_end_ts_ms=frame_timestamp_ms,
            )

        # Low motion: transition boundary or idle/resting
        self.idle_frames += 1
        inf_ms = 0.0
        if self.active_frames >= self.min_sign_frames:
            win_len = min(len(self.buffer), self.window_size)
            gloss, conf, inf_ms, _ = self.infer_window(
                list(self.buffer)[-win_len:], apply_smoothing=True
            )
            self._record_gloss(gloss, conf, frame_timestamp_ms)
            self.active_frames = 0

        if self.phrase_glosses and self.idle_frames >= self.pause_frames_to_emit:
            return self._flush_phrase(frame_timestamp_ms, motion, inf_ms)

        return RecognitionOutput(
            state="no_sign" if not self.phrase_glosses else "signing",
            gloss="NO_SIGN",
            confidence=0.0,
            phrase_glosses=list(self.phrase_glosses),
            inference_ms=inf_ms,
            motion_energy=motion,
            gesture_end_ts_ms=frame_timestamp_ms,
        )

    def _record_gloss(self, gloss: str, conf: float, timestamp_ms: int) -> None:
        # Handle NO_SIGN cleanly: stay silent and do not spam "Unclear sign"
        if gloss == "NO_SIGN":
            return

        # Gloss debouncing / duplicate collapsing (1.2s cooldown per gloss)
        last_ts = self.last_gloss_time_ms.get(gloss)
        if last_ts is not None and (timestamp_ms - last_ts) < self.gloss_cooldown_ms:
            return
        if gloss == self.last_emitted_gloss and self.phrase_glosses:
            return

        self.last_emitted_gloss = gloss
        self.last_gloss_time_ms[gloss] = timestamp_ms
        self.last_t_gloss_emit = time.time() * 1000.0
        self.phrase_glosses.append(gloss)
        self.phrase_confidences.append(conf)

    def _flush_phrase(
        self, frame_timestamp_ms: int, motion: float, inf_ms: float = 0.0
    ) -> RecognitionOutput:
        glosses = list(self.phrase_glosses)
        mean_conf = (
            float(np.mean(self.phrase_confidences))
            if self.phrase_confidences
            else 0.0
        )
        self.phrase_glosses.clear()
        self.phrase_confidences.clear()
        self.last_emitted_gloss = None
        self.active_frames = 0
        self.idle_frames = 0
        return RecognitionOutput(
            state="phrase_ready",
            gloss=glosses[-1] if glosses else "NO_SIGN",
            confidence=mean_conf,
            phrase_glosses=glosses,
            inference_ms=inf_ms,
            motion_energy=motion,
            gesture_end_ts_ms=frame_timestamp_ms,
            t_model_start=self.last_t_model_start,
            t_model_end=self.last_t_model_end,
            t_gloss_emit=self.last_t_gloss_emit,
        )
