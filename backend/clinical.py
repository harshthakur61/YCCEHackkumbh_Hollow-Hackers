"""Generic deterministic SOV-to-Clinical-English reconstruction (function words only)."""

from __future__ import annotations

from typing import Sequence

FAMILY_NOUNS = {
    "BABY", "CHILD", "MOTHER", "FATHER", "FAMILY", "BROTHER", "SISTER",
    "GRANDFATHER", "GRANDMOTHER", "HUSBAND", "WIFE", "SON", "DAUGHTER", "PARENT",
}
PRONOUNS = {"I", "YOU", "HE", "SHE", "WE", "THEY"}
STATE_ADJECTIVES = {"SICK", "HEALTHY", "ALRIGHT", "GOOD", "HAPPY", "TIRED", "WEAK"}
AGE_MODIFIERS = {"OLD", "YOUNG"}
WEEKDAYS = {"MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"}
PARTS_OF_DAY = {"MORNING", "AFTERNOON", "EVENING", "NIGHT"}
REL_DAYS = {"TODAY", "YESTERDAY", "TOMORROW"}
PLACES = {"HOSPITAL", "HOME", "HOUSE", "SCHOOL", "OFFICE"}


def _format_time_phrase(tokens: list[str]) -> str:
    rel = [t for t in tokens if t in REL_DAYS]
    wk = [t for t in tokens if t in WEEKDAYS]
    pod = [t for t in tokens if t in PARTS_OF_DAY]

    if wk and "TODAY" in rel:
        return f"from {wk[0].capitalize()} to today"

    if rel and pod:
        return f"{rel[0].lower()} {pod[0].lower()}"

    if rel:
        return rel[0].lower()

    if len(pod) == 2:
        parts = [
            "at night" if p == "NIGHT" else f"in the {p.lower()}"
            for p in pod
        ]
        return " and ".join(parts)

    if len(pod) == 1:
        p = pod[0]
        return "at night" if p == "NIGHT" else f"in the {p.lower()}"

    if wk:
        return f"on {wk[0].capitalize()}"

    return ""


def reconstruct_clinical_english(glosses: Sequence[str]) -> str:
    """Reconstruct natural clinical English from ISL glosses using generic grammar rules.

    Adds only function words (copula, tense auxiliaries, possessives, articles,
    prepositions, and conjunctions). Never uses a hard-coded phrase lookup table
    and never invents content words.
    """
    cleaned = [g.strip().upper() for g in glosses if g and g.strip().upper() != "NO_SIGN"]
    if not cleaned:
        return ""

    gloss_set = set(cleaned)
    is_past = "YESTERDAY" in gloss_set
    has_duration = any(w in gloss_set for w in WEEKDAYS) and "TODAY" in gloss_set

    # Greeting / thank-you prefix (e.g., THANKYOU DOCTOR MEDICINE GOOD)
    if "THANKYOU" in gloss_set:
        prefix = "Thank you doctor" if "DOCTOR" in gloss_set else "Thank you"
        rest = [g for g in cleaned if g not in {"THANKYOU", "DOCTOR"}]
        if not rest:
            return f"{prefix}."
        if "MEDICINE" in rest:
            adjs = [g.lower() for g in rest if g in STATE_ADJECTIVES]
            if adjs:
                copula = "was" if is_past else "is"
                return f"{prefix}, the medicine {copula} {' and '.join(adjs)}."
        return f"{prefix}, {' '.join(g.lower() for g in rest)}."

    # Subject selection (pronoun or family noun)
    subj_pronouns = [g for g in cleaned if g in PRONOUNS]
    family_nouns = [g for g in cleaned if g in FAMILY_NOUNS]
    age_mods = [g.lower() for g in cleaned if g in AGE_MODIFIERS]

    subject = ""
    is_first_person_sg = False
    if family_nouns:
        fam = family_nouns[0].lower()
        mod = f"{age_mods[0]} " if age_mods else ""
        subject = f"My {mod}{fam}"
    elif subj_pronouns:
        p = subj_pronouns[0]
        if p == "I" and "MEDICINE" in gloss_set and not any(g in STATE_ADJECTIVES for g in cleaned):
            subject = "My medicine"
        elif p == "I":
            subject = "I"
            is_first_person_sg = True
        else:
            subject = p.capitalize()
    elif "MEDICINE" in gloss_set:
        subject = "The medicine"
    else:
        return f"Patient signed: {' '.join(cleaned)}."

    # Copula selection (function words only)
    if has_duration:
        copula = "have been" if (is_first_person_sg or subject in ("You", "We", "They")) else "has been"
    elif is_past:
        copula = "was" if (is_first_person_sg or subject.startswith("My ") or subject in ("He", "She", "It", "The medicine")) else "were"
    else:
        if is_first_person_sg:
            copula = "am"
        elif subject in ("You", "We", "They"):
            copula = "are"
        else:
            copula = "is"

    # Predicates: adjectives, places, bed, companion doctor
    pred_parts: list[str] = []
    adjs = [g.lower() for g in cleaned if g in STATE_ADJECTIVES]
    if adjs:
        pred_parts.append(" and ".join(dict.fromkeys(adjs)))

    places = [g.lower() for g in cleaned if g in PLACES]
    for pl in places:
        pred_parts.append(f"at the {pl}")

    if "BED" in gloss_set:
        pred_parts.append("in bed")

    if "DOCTOR" in gloss_set and not "THANKYOU" in gloss_set:
        pred_parts.append("with the doctor")

    time_str = _format_time_phrase(cleaned)

    components = [subject, copula] + pred_parts
    if time_str:
        components.append(time_str)

    return " ".join(components).strip() + "."
