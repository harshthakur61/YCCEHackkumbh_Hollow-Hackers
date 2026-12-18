"""Confidence gating for clinical safety per MED-04 contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

PredictionStatus = Literal["confirmed_auto", "needs_confirmation", "unknown"]

HIGH_CONFIDENCE_THRESHOLD = 0.80
MEDIUM_CONFIDENCE_THRESHOLD = 0.45
UNKNOWN_SENTENCE = "Unclear sign — please repeat"

MEANING_CHANGING_NMM = {"yn_question", "wh_question", "negation"}


@dataclass(frozen=True)
class GatedPrediction:
    status: PredictionStatus
    sentence: str
    should_tts: bool
    effective_confidence: float = 0.0


def gate_prediction(
    confidence: float,
    reconstructed_sentence: str,
    nmm_tags: Sequence[Any] | None = None,
) -> GatedPrediction:
    """Apply clinical safety confidence thresholds with NMM safety fusion.

    - If an NMM tag alters meaning (question/negation), effective confidence is
      min(gloss_confidence, nmm_confidence).
    - If any meaning-altering NMM tag is marked `possible=True`, force
      `needs_confirmation` with `should_tts=False` so Doctor confirms before speaking.
    - >= 0.80: confirmed_auto (triggers Doctor TTS)
    - 0.45 - 0.79: needs_confirmation (yellow badge; triggers Doctor TTS unless `possible` NMM)
    - < 0.45: unknown (never hallucinate or silently invent clinical details)
    """
    eff_conf = float(confidence)
    has_possible_meaning_nmm = False

    if nmm_tags:
        for tag in nmm_tags:
            t_type = str(tag.get("type", "") if isinstance(tag, dict) else getattr(tag, "type", ""))
            if t_type in MEANING_CHANGING_NMM:
                t_conf = float(tag.get("confidence", 0.0) if isinstance(tag, dict) else getattr(tag, "confidence", 0.0))
                t_pos = bool(tag.get("possible", False) if isinstance(tag, dict) else getattr(tag, "possible", False))
                eff_conf = min(eff_conf, t_conf)
                if t_pos:
                    has_possible_meaning_nmm = True

    if has_possible_meaning_nmm and reconstructed_sentence.strip():
        return GatedPrediction(
            status="needs_confirmation",
            sentence=reconstructed_sentence,
            should_tts=False,
            effective_confidence=eff_conf,
        )

    if eff_conf >= HIGH_CONFIDENCE_THRESHOLD and reconstructed_sentence.strip():
        return GatedPrediction(
            status="confirmed_auto",
            sentence=reconstructed_sentence,
            should_tts=True,
            effective_confidence=eff_conf,
        )
    if eff_conf >= MEDIUM_CONFIDENCE_THRESHOLD and reconstructed_sentence.strip():
        return GatedPrediction(
            status="needs_confirmation",
            sentence=reconstructed_sentence,
            should_tts=True,
            effective_confidence=eff_conf,
        )
    return GatedPrediction(
        status="unknown",
        sentence=UNKNOWN_SENTENCE,
        should_tts=False,
        effective_confidence=eff_conf,
    )
