# Clinical Vocabulary Coverage & Replacement Proposal (INCLUDE 263 Classes)

> [!IMPORTANT]
> Per Step 3 instructions, `assets/clinical_vocabulary.json` has **not** been modified yet. This proposal awaits your approval before updating `assets/clinical_vocabulary.json` and `backend/clinical.py`.

## 1. Coverage Audit of Current `assets/clinical_vocabulary.json`

Checked against `backend/data/include/label_maps/label_map_include.json` (263 classes):
- **Fully covered:** **1 / 15** phrases (`cp-14`: `YOU MEDICINE MORNING NIGHT`).
- **Missing glosses:** `stomach`, `pain`, `fever`, `head`, `chest`, `throat`, `cough`, `breath`, `difficult`, `dizzy`, `vomit`, `allergy`, `sleep`, `blood`, `pressure`, `heart`, `water`, `drink`, `more`, `need`, `help`, `yes`, `no`, `two`, `three`, `day`, `severe`, `mild`.

| ID | Current Glosses | Present in INCLUDE | Missing in INCLUDE |
| :--- | :--- | :--- | :--- |
| `cp-01` | `I STOMACH PAIN FEVER` | `i` | `stomach`, `pain`, `fever` |
| `cp-02` | `HEAD PAIN SEVERE YESTERDAY` | `yesterday` | `head`, `pain`, `severe` |
| `cp-03` | `CHEST PAIN BREATH DIFFICULT` | — | `chest`, `pain`, `breath`, `difficult` |
| `cp-04` | `THROAT PAIN COUGH THREE DAY` | — | `throat`, `pain`, `cough`, `three`, `day` |
| `cp-05` | `I FEVER TWO DAY` | `i` | `fever`, `two`, `day` |
| `cp-06` | `I DIZZY VOMIT MORNING` | `i`, `morning` | `dizzy`, `vomit` |
| `cp-07` | `I MEDICINE ALLERGY YES` | `i`, `medicine` | `allergy`, `yes` |
| `cp-08` | `I ALLERGY NO` | `i` | `allergy`, `no` |
| `cp-09` | `NIGHT SLEEP DIFFICULT COUGH` | `night` | `sleep`, `difficult`, `cough` |
| `cp-10` | `BLOOD PRESSURE HIGH TODAY` | `high`, `today` | `blood`, `pressure` |
| `cp-11` | `I HEART FAST DIZZY` | `i`, `fast` | `heart`, `dizzy` |
| `cp-12` | `STOMACH PAIN MILD TODAY` | `today` | `stomach`, `pain`, `mild` |
| `cp-13` | `YOU WATER DRINK MORE` | `you` | `water`, `drink`, `more` |
| `cp-14` | `YOU MEDICINE MORNING NIGHT` | `you`, `medicine`, `morning`, `night` | — |
| `cp-15` | `I MEDICINE NEED HELP` | `i`, `medicine` | `need`, `help` |

---

## 2. Proposed Replacement Phrases (100% Covered by INCLUDE)

All 15 phrases below use **only** verified classes from `label_map_include.json` (3–5 glosses each):

| ID | Proposed Glosses (INCLUDE) | Clinical English Target |
| :--- | :--- | :--- |
| `cp-01` | `I SICK WEAK TODAY` | I am feeling sick and weak today. |
| `cp-02` | `I SICK YESTERDAY NIGHT` | I was sick yesterday night. |
| `cp-03` | `I COLD WEAK MORNING` | I felt cold and weak this morning. |
| `cp-04` | `I HOT SICK TODAY` | I feel hot and sick today. |
| `cp-05` | `I FALL HOSPITAL MORNING` | I had a fall and went to the hospital this morning. |
| `cp-06` | `CHILD SICK COLD NIGHT` | The child was sick with a cold at night. |
| `cp-07` | `MOTHER OLD WEAK TODAY` | My elderly mother is feeling weak today. |
| `cp-08` | `FATHER SICK BED TODAY` | My father is sick in bed today. |
| `cp-09` | `I BAD WEAK EVENING` | I feel bad and weak in the evening. |
| `cp-10` | `I ALRIGHT HEALTHY TODAY` | I am feeling alright and healthy today. |
| `cp-11` | `DOCTOR PATIENT HOSPITAL NOW` (`TODAY`) → `DOCTOR PATIENT HOSPITAL TODAY` | The doctor is seeing the patient at the hospital today. |
| `cp-12` | `BABY SICK CRY` → `BABY SICK BAD NIGHT` | The baby was very sick at night. |
| `cp-13` | `YOU EXERCISE MORNING GOOD` | Doing exercise in the morning is good for you. |
| `cp-14` | `YOU MEDICINE MORNING NIGHT` | Take this medicine in the morning and at night. |
| `cp-15` | `I MEDICINE DOCTOR THANKYOU` | Thank you doctor for the medicine. |

*(Every gloss above — `i`, `you`, `sick`, `weak`, `today`, `yesterday`, `night`, `cold`, `morning`, `hot`, `fall`, `hospital`, `child`, `mother`, `old`, `father`, `bed`, `bad`, `evening`, `alright`, `healthy`, `doctor`, `patient`, `baby`, `exercise`, `good`, `medicine`, `thankyou` — is an exact class in `label_map_include.json`.)*
