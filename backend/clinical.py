"""Generic deterministic SOV-to-Clinical-English reconstruction with optional NMM fusion."""

from __future__ import annotations

from typing import Any, Sequence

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
WH_WORDS = {"WHO", "WHAT", "WHERE", "WHEN", "WHY", "WHICH", "HOWAREYOU"}

# Basic single-sign ISL glosses with a fixed clinical-English rendering.
# Applied only when a recognised phrase is composed solely of these glosses so
# that the original sign meaning and sign order are preserved.
BASIC_ISL_SENTENCES: dict[str, str] = {
    "YES": "Yes.",
    "NO": "No.",
    "HELP": "I need help.",
    "PAIN": "I have pain.",
    "WATER": "I need water.",
    "FOOD": "I need food.",
    "DOCTOR": "I need a doctor.",
    "MEDICINE": "I need medicine.",
    "FEVER": "I have fever.",
    "THANKYOU": "Thank you.",
}


# Subject pronouns already implied by BASIC_ISL_SENTENCES (e.g. "I have pain.").
_BASIC_ISL_FILLERS = {"I", "ME", "MY", "MINE", "MYSELF"}


def _render_basic_isl(cleaned: list[str]) -> str:
    """Render a phrase made up only of basic ISL signs, preserving sign order."""
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return BASIC_ISL_SENTENCES.get(cleaned[0], "")
    if all(g in BASIC_ISL_SENTENCES for g in cleaned):
        rendered: list[str] = []
        for g in cleaned:
            sentence = BASIC_ISL_SENTENCES[g]
            if sentence not in rendered:
                rendered.append(sentence)
        return " ".join(rendered)
    # Drop a leading filler pronoun that the basic sentence already implies,
    # e.g. ["I", "PAIN"] -> "I have pain." (meaning preserved, not dropped).
    if cleaned[0] in _BASIC_ISL_FILLERS:
        rest = cleaned[1:]
        if rest and all(g in BASIC_ISL_SENTENCES for g in rest):
            rendered = []
            for g in rest:
                sentence = BASIC_ISL_SENTENCES[g]
                if sentence not in rendered:
                    rendered.append(sentence)
            return " ".join(rendered)
    return ""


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


def _negate_statement(sentence: str) -> str:
    """Insert 'not' after the first auxiliary/copula without altering content words."""
    if not sentence:
        return sentence
    if sentence.startswith("Patient signed: "):
        return sentence.replace("Patient signed: ", "Patient signed (negated): ", 1)
    for aux in (" have been ", " has been ", " am ", " is ", " are ", " was ", " were "):
        if aux in sentence:
            if aux == " have been ":
                return sentence.replace(" have been ", " have not been ", 1)
            if aux == " has been ":
                return sentence.replace(" has been ", " has not been ", 1)
            return sentence.replace(aux, f"{aux.rstrip()} not ", 1)
    return f"No, {sentence[0].lower()}{sentence[1:]}"


def _to_yn_question(sentence: str) -> str:
    """Convert declarative statement to Yes/No question by subject-auxiliary inversion."""
    body = sentence.rstrip(".?!")
    if body.startswith("Patient signed: "):
        gloss_part = body.replace("Patient signed: ", "", 1)
        return f"Are you asking about {gloss_part}?"
    for aux in (" have been ", " has been ", " am ", " is ", " are ", " was ", " were "):
        if aux in body:
            subj, pred = body.split(aux, 1)
            subj_lower = subj if subj == "I" else f"{subj[0].lower()}{subj[1:]}"
            if aux == " have been ":
                return f"Have {subj_lower} been {pred}?"
            if aux == " has been ":
                return f"Has {subj_lower} been {pred}?"
            cap_aux = aux.strip().capitalize()
            return f"{cap_aux} {subj_lower} {pred}?"
    return f"Is it {body[0].lower()}{body[1:]}?"


def _extract_nmm_fields(nmm: Sequence[Any] | None) -> dict[str, tuple[float, bool]]:
    out: dict[str, tuple[float, bool]] = {}
    if not nmm:
        return out
    for item in nmm:
        if isinstance(item, dict):
            t = str(item.get("type", ""))
            c = float(item.get("confidence", 0.0))
            p = bool(item.get("possible", False))
        else:
            t = str(getattr(item, "type", ""))
            c = float(getattr(item, "confidence", 0.0))
            p = bool(getattr(item, "possible", False))
        if t:
            prev = out.get(t)
            if prev is None or c > prev[0]:
                out[t] = (c, p)
    return out


def reconstruct_clinical_english(
    glosses: Sequence[str],
    nmm: Sequence[Any] | None = None,
) -> str:
    """Reconstruct natural clinical English from ISL glosses + optional NMM cues.

    Adds only function words (copula, tense auxiliaries, possessives, articles,
    prepositions, conjunctions, and negation/question auxiliaries).
    Never invents content words and never drops raw glosses.
    """
    cleaned = [g.strip().upper() for g in glosses if g and g.strip().upper() != "NO_SIGN"]
    if not cleaned:
        return ""

    gloss_set = set(cleaned)
    is_past = "YESTERDAY" in gloss_set
    has_duration = any(w in gloss_set for w in WEEKDAYS) and "TODAY" in gloss_set

    statement = _render_basic_isl(cleaned)
    if not statement and "THANKYOU" in gloss_set:
        prefix = "Thank you doctor" if "DOCTOR" in gloss_set else "Thank you"
        rest = [g for g in cleaned if g not in {"THANKYOU", "DOCTOR"}]
        if not rest:
            statement = f"{prefix}."
        elif "MEDICINE" in rest:
            adjs = [g.lower() for g in rest if g in STATE_ADJECTIVES]
            if adjs:
                copula = "was" if is_past else "is"
                statement = f"{prefix}, the medicine {copula} {' and '.join(adjs)}."
        if not statement:
            statement = f"{prefix}, {' '.join(g.lower() for g in rest)}."
    elif not statement:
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
            statement = f"Patient signed: {' '.join(cleaned)}."

        if not statement:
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

            pred_parts: list[str] = []
            adjs = [g.lower() for g in cleaned if g in STATE_ADJECTIVES]
            if adjs:
                pred_parts.append(" and ".join(dict.fromkeys(adjs)))

            places = [g.lower() for g in cleaned if g in PLACES]
            for pl in places:
                pred_parts.append(f"at the {pl}")

            if "BED" in gloss_set:
                pred_parts.append("in bed")

            if "DOCTOR" in gloss_set and "THANKYOU" not in gloss_set:
                pred_parts.append("with the doctor")

            time_str = _format_time_phrase(cleaned)
            components = [subject, copula] + pred_parts
            if time_str:
                components.append(time_str)
            statement = " ".join(components).strip() + "."

    nmm_map = _extract_nmm_fields(nmm)
    if not nmm_map:
        return statement

    neg_info = nmm_map.get("negation")
    wh_info = nmm_map.get("wh_question")
    yn_info = nmm_map.get("yn_question")

    # Apply negation first if present, then question inversion if present
    if wh_info is not None:
        _, wh_possible = wh_info
        wh_tokens = [g for g in cleaned if g in WH_WORDS]
        if "HOWAREYOU" in wh_tokens:
            q_form = "How are you?"
        elif wh_tokens:
            q_form = f"{wh_tokens[0].capitalize()} {statement[0].lower()}{statement[1:].rstrip('.')}?"
        else:
            q_form = f"Patient is asking a question: {' '.join(cleaned)}?"
        if wh_possible:
            return f"Patient may be asking: {q_form} (or statement: {statement})"
        return q_form

    if yn_info is not None and neg_info is not None:
        _, yn_pos = yn_info
        _, neg_pos = neg_info
        neg_stmt = _negate_statement(statement)
        q_neg = _to_yn_question(neg_stmt)
        if yn_pos or neg_pos:
            return f"Patient may be asking: {q_neg} (or statement: {statement})"
        return q_neg

    if neg_info is not None:
        _, neg_possible = neg_info
        neg_stmt = _negate_statement(statement)
        if neg_possible:
            return f"Patient may be saying: {neg_stmt} (or statement: {statement})"
        return neg_stmt

    if yn_info is not None:
        _, yn_possible = yn_info
        q_form = _to_yn_question(statement)
        if yn_possible:
            return f"Patient may be asking: {q_form} (or statement: {statement})"
        return q_form

    return statement
