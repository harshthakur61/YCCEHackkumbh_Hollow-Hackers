"""Unit tests for clinical_vocabulary.json, generic clinical.py SOV grammar, and NMM fusion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from clinical import reconstruct_clinical_english
from confidence import gate_prediction
from nmm import NmmTag


def test_vocabulary_and_grammar() -> None:
    vocab_path = ROOT_DIR / "assets" / "clinical_vocabulary.json"
    include_map_path = ROOT_DIR / "backend" / "data" / "include" / "label_maps" / "label_map_include.json"

    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    gloss_vocab = set(data["gloss_vocabulary"])
    include_keys = {k.upper() for k in json.loads(include_map_path.read_text(encoding="utf-8")).keys()}

    assert "NO_SIGN" in gloss_vocab
    assert include_keys.issubset(gloss_vocab), "gloss_vocabulary missing INCLUDE keys"

    phrases = data["clinical_phrases"]
    assert len(phrases) == 12, f"Expected 12 phrases, got {len(phrases)}"

    for p in phrases:
        for g in p["glosses"]:
            assert g in gloss_vocab, f"Phrase {p['id']} gloss {g} missing from gloss_vocabulary"
            assert g in include_keys, f"Phrase {p['id']} gloss {g} missing from INCLUDE"

        actual = reconstruct_clinical_english(p["glosses"])
        assert actual == p["english"], (
            f"Phrase {p['id']} mismatch:\n  expected: {p['english']}\n  actual:   {actual}"
        )


def test_nmm_clinical_fusion_and_safety() -> None:
    # 1. Statement (no NMM)
    stmt = reconstruct_clinical_english(["I", "SICK", "TODAY"], nmm=None)
    assert stmt == "I am sick today."

    # 2. Strong Yes/No Question
    yn_tag = [NmmTag("yn_question", 0.88, False, "brow raise 1.9 sd for 600 ms", 100, 700)]
    q_yn = reconstruct_clinical_english(["I", "SICK", "TODAY"], nmm=yn_tag)
    assert q_yn == "Am I sick today?", f"Got: {q_yn}"
    g_yn = gate_prediction(0.91, q_yn, yn_tag)
    assert g_yn.status == "confirmed_auto" and g_yn.should_tts is True and abs(g_yn.effective_confidence - 0.88) < 1e-5

    # 3. Strong Negation across different structures
    neg_tag = [NmmTag("negation", 0.85, False, "head shake 14 deg", 100, 700)]
    assert reconstruct_clinical_english(["I", "SICK", "TODAY"], nmm=neg_tag) == "I am not sick today."
    assert reconstruct_clinical_english(["CHILD", "SICK", "YESTERDAY", "EVENING"], nmm=neg_tag) == "My child was not sick yesterday evening."
    assert reconstruct_clinical_english(["I", "SICK", "MONDAY", "TODAY"], nmm=neg_tag) == "I have not been sick from Monday to today."

    # 4. Strong Wh-Question without inventing a wh-word
    wh_tag = [NmmTag("wh_question", 0.84, False, "brow furrow 1.8 sd", 100, 700)]
    q_wh = reconstruct_clinical_english(["I", "SICK", "TODAY"], nmm=wh_tag)
    assert q_wh == "Patient is asking a question: I SICK TODAY?", f"Got: {q_wh}"

    # 5. Possible (low-confidence) NMM tag must NOT flip silently or auto-speak
    pos_neg = [NmmTag("negation", 0.58, True, "head shake 9.5 deg", 100, 700)]
    hedged = reconstruct_clinical_english(["I", "SICK", "TODAY"], nmm=pos_neg)
    assert "Patient may be saying:" in hedged and "I am sick today." in hedged
    g_pos = gate_prediction(0.92, hedged, pos_neg)
    assert g_pos.status == "needs_confirmation" and g_pos.should_tts is False

    # 6. Face unavailable (empty NMM) preserves statement
    assert reconstruct_clinical_english(["BABY", "SICK", "NIGHT"], nmm=[]) == "My baby is sick at night."

    print("CLINICAL_GRAMMAR_AND_VOCAB_TESTS_OK (12/12 phrases + NMM fusion verified)")


if __name__ == "__main__":
    test_vocabulary_and_grammar()
    test_nmm_clinical_fusion_and_safety()
