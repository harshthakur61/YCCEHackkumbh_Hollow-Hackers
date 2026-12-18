# Revised Clinical Vocabulary Proposal (INCLUDE 263 Classes)

> [!IMPORTANT]
> No project files (`assets/clinical_vocabulary.json`, `backend/clinical.py`, etc.) have been edited yet. This revised proposal awaits your approval.

---

## 1. Summary & Honesty Note

Out of INCLUDE's 263 classes, most clinical symptom nouns/verbs (`stomach`, `pain`, `fever`, `head`, `chest`, `cough`, `breath`, `dizzy`, `vomit`, `allergy`, `water`, `drink`, `sleep`) do not exist. After dropping all ambiguous glosses and all low-sample (`< 10` total) classes, **12 Patient-to-Doctor phrases** (3–4 glosses each) are clinically sensible, unambiguous, and expressible using **only function words** added by `clinical.py`. Rather than padding to 15 with weak or repetitive phrases, **12** is the honest, solid set.

---

## 2. Dropped / Flagged Glosses (Not Used)

| Gloss | INCLUDE Category / Label | Train / Val / Test | Reason Dropped |
| :--- | :--- | :--- | :--- |
| `fall` | `Seasons / 64. Fall` | 11 / 1 / 3 | Means autumn season, not falling down |
| `cold` | `Adjectives / 88. cold` | 15 / 1 / 4 | Temperature adjective (with `hot`/`warm`), not viral illness |
| `hot` | `Adjectives / 87. hot` | 15 / 2 / 4 | Temperature adjective, not fever |
| `weak` | `Adjectives / 32. weak` | 6 / 0 / 2 | Risky: only 8 total samples (`0` in val) |
| `bad` | `Adjectives / 95. bad` | 15 / 2 / 4 | Quality adjective, ambiguous for severity |
| `deaf` / `blind` / `sad` / `dead` / `alive` | `Adjectives` | 6 / 1 / 1 each | Risky: only 8 total samples each (`< 10`) |

---

## 3. Gloss Audit Table (All 17 Glosses Used in the 12 Phrases)

| Gloss | Exact INCLUDE Label | INCLUDE Category | Train | Val | Test | Total | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `i` | `40. I` | `Pronouns` | 15 | 2 | 4 | 21 | Solid |
| `sick` | `98. sick` | `Adjectives` | 15 | 2 | 4 | 21 | Solid |
| `healthy` | `99. healthy` | `Adjectives` | 15 | 2 | 4 | 21 | Solid |
| `old` | `92. old` | `Adjectives` | 15 | 2 | 4 | 21 | Solid |
| `good` | `94. good` | `Adjectives` | 15 | 2 | 4 | 21 | Solid |
| `alright` | `50. Alright` | `Greetings` | 15 | 2 | 4 | 21 | Solid |
| `thankyou` | `55. Thank you` | `Greetings` | 15 | 2 | 4 | 21 | Solid |
| `baby` | `63. Baby` | `People` | 14 | 2 | 4 | 20 | Solid |
| `child` | `79. Child` | `People` | 15 | 1 | 4 | 20 | Solid |
| `mother` | `60. Mother` | `People` | 14 | 2 | 4 | 20 | Solid |
| `father` | `61. Father` | `People` | 14 | 2 | 4 | 20 | Solid |
| `family` | `68. Family` | `People` | 13 | 1 | 3 | 17 | Solid |
| `hospital` | `30. Hospital` | `Places` | 15 | 1 | 4 | 20 | Solid |
| `doctor` | `87. Doctor` | `Jobs` | 10 | 1 | 3 | 14 | Solid |
| `medicine` | `3. Medicine` | `Society` | 10 | 1 | 3 | 14 | Solid |
| `bed` | `26. Bed` | `Home` | 10 | 1 | 3 | 14 | Solid |
| `today` | `73. Today` | `Days_and_Time` | 12 | 1 | 1 | 14 | Solid |
| `yesterday` | `75. Yesterday` | `Days_and_Time` | 12 | 1 | 1 | 14 | Solid |
| `morning` | `82. Morning` | `Days_and_Time` | 12 | 1 | 1 | 14 | Solid |
| `evening` | `84. Evening` | `Days_and_Time` | 12 | 1 | 1 | 14 | Solid |
| `night` | `85. Night` | `Days_and_Time` | 13 | 1 | 1 | 15 | Solid |
| `monday` | `67. Monday` | `Days_and_Time` | 12 | 1 | 1 | 14 | Solid |

*(Every gloss above has `>= 10` train samples and `>= 14` total samples.)*

---

## 4. Proposed 12 Patient-to-Doctor Phrases

| ID | Glosses | Exact Clinical English Output | Function-Word Rules Applied |
| :--- | :--- | :--- | :--- |
| `cp-01` | `I SICK TODAY` | `I am sick today.` | `am` (present copula for `I` + adjective) |
| `cp-02` | `I SICK YESTERDAY NIGHT` | `I was sick yesterday night.` | `was` (past copula triggered by `YESTERDAY`) |
| `cp-03` | `I ALRIGHT HEALTHY TODAY` | `I am alright and healthy today.` | `am` (present copula), `and` (adjective conjunction) |
| `cp-04` | `CHILD SICK YESTERDAY EVENING` | `My child was sick yesterday evening.` | `My` (family/dependent possessive), `was` (past copula via `YESTERDAY`) |
| `cp-05` | `BABY SICK NIGHT` | `My baby is sick at night.` | `My` (possessive), `is` (present copula), `at` (preposition before `night`) |
| `cp-06` | `MOTHER OLD SICK BED` | `My old mother is sick in bed.` | `My` (possessive), `is` (present copula), `in` (locative preposition before `bed`) |
| `cp-07` | `FATHER SICK MORNING` | `My father is sick in the morning.` | `My` (possessive), `is` (present copula), `in the` (time preposition + article) |
| `cp-08` | `I HOSPITAL YESTERDAY MORNING` | `I was at the hospital yesterday morning.` | `was` (past copula via `YESTERDAY`), `at the` (locative preposition + article) |
| `cp-09` | `FAMILY HOSPITAL DOCTOR TODAY` | `My family is at the hospital with the doctor today.` | `My` (possessive), `is` (present copula), `at the` / `with the` (prepositions + articles) |
| `cp-10` | `I MEDICINE MORNING NIGHT` | `My medicine is in the morning and at night.` | `My` (possessive for `I` + noun), `is` (present copula), `in the`, `and`, `at` |
| `cp-11` | `I SICK MONDAY TODAY` | `I have been sick from Monday to today.` | `have been` (present perfect auxiliary for weekday + `TODAY`), `from ... to` |
| `cp-12` | `THANKYOU DOCTOR MEDICINE GOOD` | `Thank you doctor, the medicine is good.` | `the` (article before `medicine`), `is` (present copula) |

---

## 5. Available INCLUDE Gloss Pool (Requested Categories)

- **Adjectives (59):** `alive`, `bad`, `beautiful`, `biglarge`, `blind`, `cheap`, `clean`, `cold`, `cool`, `curved`, `dead`, `deaf`, `deep`, `dirty`, `dry`, `expensive`, `famous`, `fast`, `female`, `flat`, `good`, `happy`, `hard`, `healthy`, `heavy`, `high`, `hot`, `light`, `long`, `loose`, `loud`, `low`, `male`, `mean`, `narrow`, `new`, `nice`, `old`, `poor`, `quiet`, `rich`, `sad`, `shallow`, `short`, `sick`, `slow`, `smalllittle`, `soft`, `strong`, `tall`, `thick`, `thin`, `tight`, `ugly`, `warm`, `weak`, `wet`, `wide`, `young`
- **People (26):** `adult`, `baby`, `boy`, `brother`, `child`, `crowd`, `daughter`, `family`, `father`, `friend`, `girl`, `grandfather`, `grandmother`, `husband`, `king`, `man`, `mother`, `neighbour`, `parent`, `player`, `president`, `queen`, `sister`, `son`, `wife`, `woman`
- **Places (19):** `bank`, `city`, `court`, `ground`, `hospital`, `house`, `india`, `library`, `location`, `market`, `office`, `park`, `restaurant`, `school`, `storeorshop`, `streetorroad`, `temple`, `trainstation`, `university`
- **Days_and_Time (22):** `afternoon`, `evening`, `friday`, `hour`, `minute`, `monday`, `month`, `morning`, `night`, `saturday`, `second`, `secondnumber`, `sunday`, `thursday`, `time`, `today`, `tomorrow`, `tuesday`, `wednesday`, `week`, `year`, `yesterday`
- **Pronouns (8):** `he`, `i`, `it`, `she`, `they`, `we`, `you`, `youplural`
- **Greetings (9):** `alright`, `goodafternoon`, `goodevening`, `goodmorning`, `goodnight`, `hello`, `howareyou`, `pleased`, `thankyou`
- **Society (23):** `attack`, `ball`, `bill`, `death`, `election`, `energy`, `exercise`, `god`, `gun`, `marriage`, `medicine`, `money`, `newspaper`, `peace`, `price`, `raceethnicity`, `religion`, `science`, `sign`, `sport`, `team`, `technology`, `war`
