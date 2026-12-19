"""M5-optimized continuous ISL sliding-window streaming recognition engine."""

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

from config import (
    AGREE_N,
    COOLDOWN_MS,
    EMA_ALPHA,
    EMA_STEPS,
    END_SILENCE_MS,
    ENFORCE_RECOGNITION_ALLOWLIST,
    FEATURE_DIM_WITH_FACE,
    MAX_PHRASE_GLOSSES,
    MIN_EMIT_CONFIDENCE,
    MOTION_ACTIVE_THRESHOLD,
    STRIDE,
    WINDOW,
)

FEATURE_DIM = FEATURE_DIM_WITH_FACE
MODELS_DIR = Path(__file__).resolve().parent / "models"
CLINICAL_MODEL_PATH = MODELS_DIR / "clinical_gru.pt"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"
DEFAULT_MODEL_PATH = MODELS_DIR / "isl_temporal.pt"
VOCAB_PATH = Path(__file__).resolve().parent.parent / "assets" / "clinical_vocabulary.json"

# Rapid custom ISL vocabulary (recorded locally) + the basic signs we target.
CUSTOM_ISL_MODEL_PATH = MODELS_DIR / "isl_custom_gru.pt"
CUSTOM_ISL_LABEL_MAP_PATH = MODELS_DIR / "label_map_custom.json"
ISL_TARGET_SIGNS = [
    "YES",
    "NO",
    "HELP",
    "PAIN",
    "WATER",
    "FOOD",
    "DOCTOR",
    "MEDICINE",
    "FEVER",
    "THANKYOU",
]

# Signs recorded locally by the user (see backend/data/clinical/*). When
# ENFORCE_RECOGNITION_ALLOWLIST is on, the recognizer can only emit these plus
# the basic clinical target signs, so INCLUDE-only classes are never output.
RECORDED_SIGNS = [
    "CHEST",
    "COLD",
    "FAMILY",
    "FRIEND",
    "HAPPY",
    "HEAD",
    "HELLO",
    "HOWAREYOU",
    "I",
    "PAIN",
    "SICK",
    "STOMACH",
    "TODAY",
    "YES",
    "YOU",
]
RECOGNITION_ALLOWLIST = sorted({*RECORDED_SIGNS, *ISL_TARGET_SIGNS})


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
    top3: list[tuple[str, float]] | None = None


class ContinuousISLRecognizer:
    """Continuous sliding-window streaming ISL recognizer.

    Signs are emitted the moment they are confirmed (AGREE_N agreement) while the
    signer keeps moving, so interpretation + speech stream out continuously.
    END_SILENCE_MS now only bounds the running sequence: it resets once the signer
    settles (hands lowered or low motion) or the sequence reaches MAX_PHRASE_GLOSSES.
    """

    def __init__(
        self,
        seed: int = 42,
        window_size: int = WINDOW,
        stride: int = STRIDE,
        agree_n: int = AGREE_N,
        cooldown_ms: int = COOLDOWN_MS,
        end_silence_ms: int = END_SILENCE_MS,
        motion_active_threshold: float = MOTION_ACTIVE_THRESHOLD,
        min_emit_confidence: float = MIN_EMIT_CONFIDENCE,
        ema_alpha: float = EMA_ALPHA,
        max_phrase_glosses: int = MAX_PHRASE_GLOSSES,
        expected_input_dim: int | None = None,
        model_path: Path = CLINICAL_MODEL_PATH,
        label_map_path: Path = LABEL_MAP_PATH,
        allowed_glosses: set[str] | None = None,
    ) -> None:
        set_deterministic_seed(seed)
        self.device = select_device(prefer_mps=True)
        self.window_size = window_size
        self.stride = max(1, stride)
        self.agree_n = max(1, agree_n)
        self.cooldown_ms = cooldown_ms
        self.end_silence_ms = end_silence_ms
        self.motion_active_threshold = motion_active_threshold
        self.min_emit_confidence = min_emit_confidence
        self.ema_alpha = ema_alpha
        self.max_phrase_glosses = max(1, max_phrase_glosses)
        self.checkpoint_loaded = False
        self.input_dim = expected_input_dim or FEATURE_DIM
        self.model_name: str = model_path.name

        if model_path.exists() and label_map_path.exists():
            label_data = json.loads(label_map_path.read_text(encoding="utf-8"))
            self.vocab = [str(g).upper() for g in label_data["id_to_label"]]
            ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
            ckpt_dim = int(ckpt.get("feature_dim", FEATURE_DIM))
            if expected_input_dim is not None and ckpt_dim != expected_input_dim:
                raise ValueError(
                    f"Checkpoint feature_dim={ckpt_dim} mismatches expected_input_dim={expected_input_dim}"
                )
            self.input_dim = ckpt_dim
            self.window_size = int(ckpt.get("seq_len", window_size))
            self.model = ClinicalGRUModel(
                input_dim=self.input_dim,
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
                input_dim=self.input_dim,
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

        with torch.no_grad():
            dummy = torch.zeros((1, self.window_size, self.input_dim), device=self.device)
            _ = self.model(dummy)

        # Restrict emitted signs to an allowlist (recorded + basic clinical signs).
        # Everything outside it collapses to NO_SIGN via a probability mask, so
        # INCLUDE-only classes can never be predicted.
        if allowed_glosses is None and ENFORCE_RECOGNITION_ALLOWLIST:
            allowed_glosses = set(RECOGNITION_ALLOWLIST)
        self.allowed_glosses: set[str] | None = (
            {str(g).upper() for g in allowed_glosses} if allowed_glosses else None
        )
        self._allowed_mask: np.ndarray | None = None
        if self.allowed_glosses is not None:
            allowed = self.allowed_glosses | {"NO_SIGN"}
            self._allowed_mask = np.array(
                [1.0 if g in allowed else 0.0 for g in self.vocab], dtype=np.float32
            )

        self.buffer: deque[np.ndarray] = deque(maxlen=max(self.window_size, 45))
        self.prob_history: deque[np.ndarray] = deque(maxlen=EMA_STEPS)
        self.recent_preds: deque[str] = deque(maxlen=self.agree_n)
        self.stride_counter: int = 0
        self.idle_start_ts_ms: int | None = None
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
        self.recent_preds.clear()
        self.stride_counter = 0
        self.idle_start_ts_ms = None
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
        """Light 2-step EMA probability smoothing."""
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
        """Run single-window (1, WINDOW, input_dim) inference."""
        arr = np.asarray(window, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected (T, {self.input_dim}) window, got {arr.shape}")

        if arr.shape[0] < self.window_size:
            pad = np.repeat(arr[-1:, :], self.window_size - arr.shape[0], axis=0)
            arr = np.concatenate([arr, pad], axis=0)
        elif arr.shape[0] > self.window_size:
            arr = arr[-self.window_size :]

        t_start_wall = time.time() * 1000.0
        t0 = time.perf_counter()
        with torch.no_grad():
            tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        t_end_wall = time.time() * 1000.0
        self.last_t_model_start = t_start_wall
        self.last_t_model_end = t_end_wall

        # Zero out disallowed classes before smoothing/argmax so the best allowed
        # sign wins. The confidence stays the model's raw probability for the
        # chosen sign (not renormalised), keeping the emit gate conservative.
        if self._allowed_mask is not None:
            probs = probs * self._allowed_mask

        if apply_smoothing:
            probs = self._smooth_probabilities(probs)

        top_indices = np.argsort(probs)[::-1][:3]
        top3 = [(self.vocab[int(i)], float(probs[int(i)])) for i in top_indices]
        return top3[0][0], top3[0][1], latency_ms, top3

    def push_frame(self, features: Sequence[float], frame_timestamp_ms: int) -> RecognitionOutput:
        """Process one incoming normalized feature frame with sliding-window streaming."""
        feat = np.asarray(features, dtype=np.float32)
        if feat.shape != (self.input_dim,):
            raise ValueError(f"Expected {self.input_dim} features, got {feat.shape}")

        motion = (
            self._compute_motion_energy(self.buffer[-1], feat)
            if len(self.buffer) > 0
            else 0.0
        )
        self.buffer.append(feat)

        hands_visible = self._hands_present(feat)

        if not hands_visible:
            # Hands lowered out of view: clear agreement and count toward phrase-end silence
            self.recent_preds.clear()
            self.stride_counter = 0

            if self.idle_start_ts_ms is None:
                self.idle_start_ts_ms = frame_timestamp_ms
            idle_elapsed = frame_timestamp_ms - self.idle_start_ts_ms
            if idle_elapsed >= 150:
                self.last_emitted_gloss = None

            if idle_elapsed >= self.end_silence_ms:
                self._reset_utterance()

            return RecognitionOutput(
                state="no_sign" if not self.phrase_glosses else "signing",
                gloss="NO_SIGN",
                confidence=1.0,
                phrase_glosses=list(self.phrase_glosses),
                inference_ms=0.0,
                motion_energy=motion,
                gesture_end_ts_ms=frame_timestamp_ms,
            )

        # Hands are visible: run sliding-window model every STRIDE frames even if a sign is held steady
        self.stride_counter += 1

        if self.stride_counter < self.stride or len(self.buffer) < min(8, self.window_size):
            return RecognitionOutput(
                state="signing" if self.phrase_glosses else "no_sign",
                gloss=self.last_emitted_gloss or "NO_SIGN",
                confidence=0.0,
                phrase_glosses=list(self.phrase_glosses),
                inference_ms=0.0,
                motion_energy=motion,
                gesture_end_ts_ms=frame_timestamp_ms,
            )

        self.stride_counter = 0
        win = list(self.buffer)[-self.window_size :]
        gloss, conf, inf_ms, top3 = self.infer_window(win, apply_smoothing=True)

        if gloss == "NO_SIGN" or conf < self.min_emit_confidence:
            self.recent_preds.clear()
            # Only treat as silence if hands are also relatively still or model predicts NO_SIGN
            if gloss == "NO_SIGN" or motion < self.motion_active_threshold:
                if self.idle_start_ts_ms is None:
                    self.idle_start_ts_ms = frame_timestamp_ms
                idle_elapsed = frame_timestamp_ms - self.idle_start_ts_ms
                if idle_elapsed >= 150:
                    self.last_emitted_gloss = None
                if idle_elapsed >= self.end_silence_ms:
                    self._reset_utterance()
            else:
                self.idle_start_ts_ms = None

            return RecognitionOutput(
                state="no_sign" if not self.phrase_glosses else "signing",
                gloss="NO_SIGN",
                confidence=conf,
                phrase_glosses=list(self.phrase_glosses),
                inference_ms=inf_ms,
                motion_energy=motion,
                gesture_end_ts_ms=frame_timestamp_ms,
                top3=top3,
            )

        self.idle_start_ts_ms = None
        self.recent_preds.append(gloss)
        emitted = False
        if (
            len(self.recent_preds) == self.agree_n
            and len(set(self.recent_preds)) == 1
        ):
            prev_count = len(self.phrase_glosses)
            self._record_gloss(gloss, conf, frame_timestamp_ms)
            emitted = len(self.phrase_glosses) > prev_count

        if emitted:
            # Stream each confirmed sign out immediately, then keep the running
            # sequence so interpretation/speech continue while the signer moves.
            out = self._emit_sign(gloss, conf, frame_timestamp_ms, motion, inf_ms, top3)
            if len(self.phrase_glosses) >= self.max_phrase_glosses:
                self._reset_utterance()
            return out

        return RecognitionOutput(
            state="signing",
            gloss=gloss,
            confidence=conf,
            phrase_glosses=list(self.phrase_glosses),
            inference_ms=inf_ms,
            motion_energy=motion,
            gesture_end_ts_ms=frame_timestamp_ms,
            top3=top3,
        )

    def _record_gloss(self, gloss: str, conf: float, timestamp_ms: int) -> None:
        if gloss == "NO_SIGN":
            return
        if gloss == self.last_emitted_gloss:
            return
        last_ts = self.last_gloss_time_ms.get(gloss)
        if last_ts is not None and (timestamp_ms - last_ts) < self.cooldown_ms:
            return

        self.last_emitted_gloss = gloss
        self.last_gloss_time_ms[gloss] = timestamp_ms
        self.last_t_gloss_emit = time.time() * 1000.0
        self.phrase_glosses.append(gloss)
        self.phrase_confidences.append(conf)

    def _emit_sign(
        self,
        gloss: str,
        conf: float,
        timestamp_ms: int,
        motion: float,
        inf_ms: float = 0.0,
        top3: list[tuple[str, float]] | None = None,
    ) -> RecognitionOutput:
        """Emit the just-confirmed sign immediately, keeping the running sequence.

        Unlike the old silence-based flush, this fires the moment a sign is
        confirmed so interpretation + speech stream out continuously while the
        signer keeps moving. The full running sequence is surfaced via
        `phrase_glosses`, and consumers reconstruct the sentence from that whole
        sequence so every recognised sign is used (none are dropped).
        """
        return RecognitionOutput(
            state="phrase_ready",
            gloss=gloss,
            confidence=conf,
            phrase_glosses=list(self.phrase_glosses),
            inference_ms=inf_ms,
            motion_energy=motion,
            gesture_end_ts_ms=timestamp_ms,
            t_model_start=self.last_t_model_start,
            t_model_end=self.last_t_model_end,
            t_gloss_emit=self.last_t_gloss_emit,
            top3=top3,
        )

    def _reset_utterance(self) -> None:
        """Drop the running sequence (bounds memory) without emitting anything.

        Called once the signer settles past END_SILENCE_MS or the sequence reaches
        MAX_PHRASE_GLOSSES. `last_emitted_gloss` is intentionally preserved so a
        held sign is not re-emitted immediately after a reset.
        """
        self.phrase_glosses.clear()
        self.phrase_confidences.clear()
        self.recent_preds.clear()
        self.idle_start_ts_ms = None
        self.stride_counter = 0
