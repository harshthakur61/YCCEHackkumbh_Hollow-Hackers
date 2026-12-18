"""Deterministic SOV-to-Clinical-English reconstruction for ISL gloss sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

VOCAB_PATH = Path(__file__).resolve().parent.parent / "assets" / "clinical_vocabulary.json"

BODY_PARTS = {"STOMACH", "HEAD", "CHEST", "THROAT", "HEART"}
SYMPTOMS = {"PAIN", "FEVER", "COUGH", "DIZZY", "VOMIT", "ALLERGY"}
SEVERITY = {"SEVERE": "severe", "MILD": "mild", "HIGH": "high"}
TIME_MARKERS = {
    "TODAY": "today",
    "YESTERDAY": "since yesterday",
    "MORNING": "this morning",
    "NIGHT": "at night",
}
NUMBERS = {"TWO": "two", "THREE": "three"}


def _load_phrase_table() -> dict[tuple[str, ...], str]:
    if not VOCAB_PATH.exists():
        return {}
    data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    table: dict[tuple[str, ...], str] = {}
    for entry in data.get("clinical_phrases", []):
        glosses = tuple(g.upper() for g in entry.get("glosses", []))
        english = entry.get("english", "").strip()
        if glosses and english:
            table[glosses] = english
    return table


PHRASE_TABLE = _load_phrase_table()


def reconstruct_clinical_english(glosses: Sequence[str]) -> str:
    """Reconstruct natural clinical English from an ISL SOV gloss sequence.

    Uses exact clinical phrase rules first, then falls back to deterministic
    SOV-to-English clinical grammar composition so unseen 3-5 sign chains
    still produce safe, faithful English without hallucination.
    """
    cleaned = [g.strip().upper() for g in glosses if g and g.strip().upper() != "NO_SIGN"]
    if not cleaned:
        return ""

    key = tuple(cleaned)
    if key in PHRASE_TABLE:
        return PHRASE_TABLE[key]

    # Deterministic compositional SOV -> Clinical English rules
    gloss_set = set(cleaned)

    # Negation handling
    is_negated = "NO" in gloss_set

    # Duration (e.g., TWO DAY, THREE DAY)
    duration_phrase = ""
    for num_gloss, num_word in NUMBERS.items():
        if num_gloss in gloss_set and "DAY" in gloss_set:
            duration_phrase = f"for {num_word} days"
            break

    # Time marker
    time_phrase = ""
    for t_gloss, t_text in TIME_MARKERS.items():
        if t_gloss in gloss_set:
            time_phrase = t_text
            break

    # Severity
    severity_word = ""
    for s_gloss, s_word in SEVERITY.items():
        if s_gloss in gloss_set:
            severity_word = s_word
            break

    # Body parts & symptoms
    body_parts = [g.lower() for g in cleaned if g in BODY_PARTS]
    symptoms = [g.lower() for g in cleaned if g in SYMPTOMS]

    # Subject detection
    subject = "I"
    if "YOU" in gloss_set:
        subject = "You"

    clauses: list[str] = []

    if "BREATH" in gloss_set and "DIFFICULT" in gloss_set:
        clauses.append("difficulty breathing")
    if "SLEEP" in gloss_set and "DIFFICULT" in gloss_set:
        clauses.append("difficulty sleeping")
    if "BLOOD" in gloss_set and "PRESSURE" in gloss_set:
        bp_desc = f"{severity_word} blood pressure".strip() if severity_word else "blood pressure"
        clauses.append(bp_desc)
    if "HEART" in gloss_set and "FAST" in gloss_set:
        clauses.append("a fast heartbeat")

    if body_parts and "pain" in symptoms:
        for bp in body_parts:
            if bp == "head":
                clauses.append(f"{severity_word} headache".strip())
            elif bp == "throat":
                clauses.append(f"{severity_word} sore throat".strip())
            else:
                clauses.append(f"{severity_word} {bp} pain".strip())
        symptoms = [s for s in symptoms if s != "pain"]

    for sym in symptoms:
        if sym == "vomit":
            clauses.append("vomiting")
        elif sym == "dizzy":
            clauses.append("dizziness")
        elif sym == "allergy":
            clauses.append("an allergy")
        else:
            clauses.append(f"{severity_word} {sym}".strip() if severity_word and sym == "fever" else sym)

    if "MEDICINE" in gloss_set and not clauses:
        if "NEED" in gloss_set or "HELP" in gloss_set:
            clauses.append("medicine and medical help")
        else:
            clauses.append("medicine")

    if body_parts and not clauses:
        for bp in body_parts:
            clauses.append(f"{severity_word} {bp} discomfort".strip())

    if not clauses:
        # Safe literal gloss fallback without inventing clinical details
        return f"Patient signed: {' '.join(cleaned)}."

    joined = " and ".join(dict.fromkeys(clauses))
    if is_negated:
        sentence = f"{subject} do not have {joined}"
    elif duration_phrase:
        sentence = f"{subject} have had {joined} {duration_phrase}"
    else:
        sentence = f"{subject} have {joined}"

    if time_phrase and time_phrase not in sentence:
        sentence = f"{sentence} {time_phrase}"

    return sentence.strip() + "."
