# Data dictionary — Clinical NLP (P11)

## Corpus
MTSamples (CC0): description, medical_specialty, sample_name, transcription,
keywords. Notes with transcription text are analyzed.

## De-identification categories
| Category | Meaning | Detector |
|---|---|---|
| NAME | patient names | titles, PATIENT: header, First+Last dictionary, initial+Last |
| DATE | dates (DOB, visit) | 4 numeric formats + month-name format |
| AGE90 | ages over 89 (HIPAA) | numeric and spelled-out ninety-X forms |
| PHONE | phone numbers | 4 formats incl. bare 10-digit |
| ID | MRN / account / SSN-like | labelled numbers + SSN pattern |
| LOCATION | addresses, city/state/ZIP, bare cities | street pattern, city-state-ZIP, gazetteer |
| EMAIL | email addresses | standard pattern |

Scoring: span-overlap match per category; precision/recall/F1 reported with
gold/predicted/TP counts. Injected PHI is synthetic (seed 42).

## Extraction outputs (note_level.jsonl.gz)
note_id, specialty, sample_name, medications {name: count},
problems_affirmed {canonical problem: count}, problems_negated {same}.
Negation: NegEx-style triggers within a 7-token pre-window / 4-token
post-window, clause-break aware, pseudo-negations excluded.

## Tables
deid_scores.csv · top_medications.csv · top_problems.csv ·
negation_by_problem.csv · by_specialty.csv · medication_dictionary.csv
(with RxCUI) · problem_dictionary.csv · weak_label_eval.csv (weak labels:
corpus keywords/sample_name — agreement proxies, not gold precision/recall).
