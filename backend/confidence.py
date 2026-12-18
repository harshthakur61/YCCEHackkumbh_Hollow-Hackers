"""Confidence gating for clinical safety per MED-04 contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PredictionStatus = Literal["confirmed_auto", "needs_confirmation", "unknown"]

HIGH_CONFIDENCE_THRESHOLD = 0.80
MEDIUM_CONFIDENCE_THRESHOLD = 0.55
UNKNOWN_SENTENCE = "Unclear sign — please repeat"


@dataclass(frozen=True)
class GatedPrediction:
    status: PredictionStatus
    sentence: str
    should_tts: bool


def gate_prediction(confidence: float, reconstructed_sentence: str) -> GatedPrediction:
    """Apply clinical safety confidence thresholds.

    - >= 0.80: confirmed_auto (triggers Doctor TTS)
    - 0.55 - 0.79: needs_confirmation (yellow badge; requires Doctor/Patient confirm)
    - < 0.55: unknown (never hallucinate or silently invent clinical details)
    """
    if confidence >= HIGH_CONFIDENCE_THRESHOLD and reconstructed_sentence.strip():
        return GatedPrediction(
            status="confirmed_auto",
            sentence=reconstructed_sentence,
            should_tts=True,
        )
    if confidence >= MEDIUM_CONFIDENCE_THRESHOLD and reconstructed_sentence.strip():
        return GatedPrediction(
            status="needs_confirmation",
            sentence=reconstructed_sentence,
            should_tts=True,
        )
    return GatedPrediction(
        status="unknown",
        sentence=UNKNOWN_SENTENCE,
        should_tts=False,
    )
