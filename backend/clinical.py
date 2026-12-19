"""Generic deterministic SOV-to-Clinical-English reconstruction with optional NMM fusion."""

from __future__ import annotations

from typing import Any, Sequence

FAMILY_NOUNS = {
    "BABY", "CHILD", "MOTHER", "FATHER", "FAMILY", "BROTHER", "SISTER",
    "GRANDFATHER", "GRANDMOTHER", "HUSBAND", "WIFE", "SON", "DAUGHTER", "PARENT",
}
# Nouns that can head a possessive subject phrase, e.g. "My friend is sick.".
PERSON_NOUNS = FAMILY_NOUNS | {"FRIEND"}
PRONOUNS = {"I", "YOU", "HE", "SHE", "WE", "THEY"}
STATE_ADJECTIVES = {"SICK", "HEALTHY", "ALRIGHT", "GOOD", "HAPPY", "TIRED", "WEAK"}
AGE_MODIFIERS = {"OLD", "YOUNG"}
WEEKDAYS = {"MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"}
PARTS_OF_DAY = {"MORNING", "AFTERNOON", "EVENING", "NIGHT"}
REL_DAYS = {"TODAY", "YESTERDAY", "TOMORROW"}
PLACES = {"HOSPITAL", "HOME", "HOUSE", "SCHOOL", "OFFICE"}
WH_WORDS = {"WHO", "WHAT", "WHERE", "WHEN", "WHY", "WHICH", "HOWAREYOU"}

# Body locations and complaint nouns, so a phrase like ["I", "HEAD", "PAIN"]
# renders "I have pain in my head." (every sign is used, none is dropped).
BODY_PARTS = {
    "HEAD", "FACE", "EYE", "EYES", "EAR", "EARS", "NOSE", "MOUTH", "TOOTH",
    "TEETH", "TONGUE", "THROAT", "NECK", "SHOULDER", "ARM", "ELBOW", "WRIST",
    "HAND", "FINGER", "CHEST", "STOMACH", "BACK", "HEART", "KNEE", "LEG",
    "ANKLE", "FOOT", "SKIN", "BONE",
}
SYMPTOM_NOUNS = {"PAIN", "FEVER", "COUGH", "COLD", "INJURY", "WOUND"}
# Countable symptoms take an article ("I have a cold."); uncountable ones don't.
_COUNTABLE_SYMPTOMS = {"COLD", "FEVER", "COUGH", "INJURY", "WOUND"}


def _symptom_noun(symptom: str) -> str:
    """Add an article to countable symptom nouns so the phrase reads naturally."""
    return f"a {symptom}" if symptom.upper() in _COUNTABLE_SYMPTOMS else symptom

# Glosses whose natural English surface form differs from the raw gloss string,
# used only by the "no sign may be dropped" safety check below.
_SURFACE_ALIASES = {"THANKYOU": "thank"}

# Basic single-sign ISL glosses with a fixed clinical-English rendering.
# Applied only when a recognised phrase is composed solely of these glosses so
# that the original sign meaning and sign order are preserved.
BASIC_ISL_SENTENCES: dict[str, str] = {
    "HELLO": "Hello.",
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


# Gendered family nouns, used to pick a matching possessive for body locations.
_MASC_FAMILY = {"FATHER", "BROTHER", "SON", "GRANDFATHER", "HUSBAND"}
_FEM_FAMILY = {"MOTHER", "SISTER", "DAUGHTER", "GRANDMOTHER", "WIFE"}


def _subject_possessive(subject: str) -> str:
    """Possessive determiner agreeing with a subject phrase built below."""
    if subject == "I":
        return "my"
    if subject == "You":
        return "your"
    if subject == "We":
        return "our"
    if subject == "They":
        return "their"
    if subject == "He":
        return "his"
    if subject == "She":
        return "her"
    if subject.startswith("My "):
        head = subject.rsplit(" ", 1)[-1].upper()
        if head in _MASC_FAMILY:
            return "his"
        if head in _FEM_FAMILY:
            return "her"
        return "their"
    return "their"


def _render_complaint(
    subject: str, body_parts: list[str], symptoms: list[str], is_past: bool
) -> str:
    """Render a body-location complaint so that every sign is used.

    e.g. subject "I" + body_parts ["head"] + symptoms ["pain"] ->
    "I have pain in my head." Returns "" when there is no symptom to report.
    """
    if not subject or not symptoms:
        return ""
    if is_past:
        verb = "had"
    elif subject in ("He", "She", "It") or subject.startswith("My "):
        verb = "has"
    else:
        verb = "have"
    clause = f"{subject} {verb} {' and '.join(_symptom_noun(s) for s in dict.fromkeys(symptoms))}"
    if body_parts:
        clause += f" in {_subject_possessive(subject)} {' and '.join(dict.fromkeys(body_parts))}"
    return clause + "."


def _missing_glosses(cleaned: list[str], statement: str) -> list[str]:
    """Content glosses whose surface form is absent from the rendered sentence."""
    lowered = statement.lower()
    squashed = lowered.replace(" ", "").replace("-", "").replace("_", "")
    missing: list[str] = []
    for gloss in cleaned:
        if gloss in PRONOUNS or gloss in _BASIC_ISL_FILLERS:
            # Pronouns may surface as a possessive/implied subject ("I" -> "my").
            continue
        surface = _SURFACE_ALIASES.get(gloss, gloss.lower())
        if surface in lowered or surface.replace(" ", "").replace("_", "") in squashed:
            continue
        missing.append(gloss)
    return missing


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
        person_nouns = [g for g in cleaned if g in PERSON_NOUNS]
        age_mods = [g.lower() for g in cleaned if g in AGE_MODIFIERS]
        parts_of_day = [g for g in cleaned if g in PARTS_OF_DAY]

        # Conversational greeting signs form their own sentences.
        greeting = ""
        if "HELLO" in gloss_set:
            greeting = "Hello."
        elif "HOWAREYOU" in gloss_set:
            greeting = "How are you?"
        elif (
            "GOOD" in gloss_set
            and len(parts_of_day) == 1
            and set(cleaned) <= {"GOOD", "I", "YOU", *parts_of_day}
        ):
            greeting = f"Good {parts_of_day[0].lower()}."

        subject = ""
        is_first_person_sg = False
        age_used_as_modifier = False
        if greeting:
            residual = [
                g for g in cleaned if g not in {"HELLO", "HOWAREYOU", "GOOD", "YOU", *parts_of_day}
            ]
            rest = reconstruct_clinical_english(residual) if residual else ""
            statement = f"{greeting} {rest}" if rest and rest not in ("I.", "You.") else greeting
        elif person_nouns:
            noun = person_nouns[0].lower()
            mod = f"{age_mods[0]} " if age_mods else ""
            subject = f"My {mod}{noun}"
            age_used_as_modifier = bool(age_mods)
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
            # ISL frequently drops the subject; default to the implied first person
            # so a bare predicate ("SICK") still forms "I am sick." rather than a
            # raw gloss dump.
            subject = "I"
            is_first_person_sg = True

        if not statement:
            body_parts = [g.lower() for g in cleaned if g in BODY_PARTS]
            symptoms = [g.lower() for g in cleaned if g in SYMPTOM_NOUNS]
            complaint = _render_complaint(subject, body_parts, symptoms, is_past)
            if complaint:
                statement = complaint
            elif body_parts:
                possessor = _subject_possessive(subject)
                statement = f"{possessor.capitalize()} {' and '.join(dict.fromkeys(body_parts))}."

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
            # An age sign ("old") modifies the noun when one is present ("My old
            # mother"), otherwise it is the predicate adjective ("I am old.").
            if age_mods and not age_used_as_modifier:
                adjs = age_mods + adjs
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
            is_pronoun_subject = subject.upper() in PRONOUNS
            if pred_parts:
                components = [subject, copula] + pred_parts
                if time_str:
                    components.append(time_str)
                statement = " ".join(components).strip() + "."
            elif time_str and is_pronoun_subject:
                # Only a time sign (and an implied/pronoun subject) was given:
                # render the time itself instead of an incoherent "I am today.".
                statement = time_str[:1].upper() + time_str[1:] + "."
            elif time_str:
                statement = " ".join([subject, copula, time_str]).strip() + "."
            else:
                # No predicate sign: keep the subject alone instead of a bare "I am.".
                statement = f"{subject}."

    # Safety net: never silently drop a recognised sign from the rendered sentence.
    if _missing_glosses(cleaned, statement):
        statement = f"Patient signed: {' '.join(cleaned)}."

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
