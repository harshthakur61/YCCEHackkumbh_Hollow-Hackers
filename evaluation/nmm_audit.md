# Facial Non-Manual Marker (NMM) Audit of AI4Bharat INCLUDE

## 1. Question & Negation Gloss Audit (`label_map_include.json`, 263 classes)

Audited all 263 normalized INCLUDE class labels in `backend/data/include/label_maps/label_map_include.json`:

| Category | Matched INCLUDE Classes | Notes |
| :--- | :--- | :--- |
| **Question Words / Phrases** | `howareyou` (`Greetings / 49. How are you`: 15 train / 2 val / 4 test) | Greeting phrase only. **0 standalone wh-question glosses** (`who`, `what`, `where`, `when`, `why`, `which`, `question` are absent from INCLUDE). |
| **Negation Signs** | *None* | Substring matches (`afternoon`, `goodafternoon`, `technology`, `bad`) are unrelated nouns/adjectives. **0 standalone negation glosses** (`no`, `not`, `never`, `none`, `nothing`, `dont`, `cant` are absent from INCLUDE). |
| **Affirmation / Yes-No** | `alright` (`Greetings / 50. Alright`), `good` (`Adjectives / 94. good`) | Evaluative/greeting signs only; **0** dedicated `yes` or `no` lexical signs. |

### Implication for NMM Design
Because INCLUDE contains **no** grammatical question/negation annotations and **no** standalone negation or wh-question signs:
1. INCLUDE **must never** be used as positive training data for question or negation NMM classes.
2. INCLUDE **is** used strictly for:
   - Computing population neutral-face baseline statistics (`mean` and `std` across the **train** split only, saved to `backend/models/nmm_population_stats.json`).
   - Evaluating the **false-positive rate** on isolated neutral-face signs from the official **test** split (`manifest_152.csv`).
3. Positive NMM data for `yn_question`, `wh_question`, `negation`, `emphasis`, and `affirmation` must be collected via the consent-gated NMM recorder (`/record`) across multiple signers (signer-independent splits).
