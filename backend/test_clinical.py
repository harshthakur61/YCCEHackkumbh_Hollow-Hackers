"""Unit tests for clinical_vocabulary.json and generic clinical.py SOV grammar."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from clinical import reconstruct_clinical_english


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

    print(f"CLINICAL_GRAMMAR_AND_VOCAB_TESTS_OK ({len(phrases)}/12 phrases verified)")


if __name__ == "__main__":
    test_vocabulary_and_grammar()
