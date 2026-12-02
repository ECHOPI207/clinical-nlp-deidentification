# Clinical NLP: De-identification & Extraction — report

## Question
Can a transparent rules pipeline (regex + dictionaries + context) remove PHI
from clinical notes and turn the text into structured problems, medications
and negations — with performance measured, not asserted?

## Data and method
MTSamples medical transcriptions (CC0): 4,966 notes with text
across 40 specialties. The corpus is already de-identified, so
**synthetic PHI with known ground truth was injected** (seed 42:
names, dates in four formats, MRNs, phones in four formats, street addresses,
cities, ages over 89 numeric and spelled out, emails) —
46,667 instances. A regex + dictionary + context detector was scored
span-by-span. Extraction uses a 255-drug
dictionary validated against the RxNorm API
(250 with RxCUIs), a
150-condition dictionary with synonyms, and
NegEx-style negation rules. Output: one JSON record per note.

## De-identification results
- **Overall precision 0.875, recall 0.963, F1 0.917**
  on 46,667 injected instances.
- Perfect categories: EMAIL, ID, PHONE (F1 1.000); AGE90 F1 0.996 (spelled-out
  ages included); DATE recall 1.000, precision 0.892 — most date "false
  positives" are date-like strings already present in the source notes.
- **NAME is the weak spot:** recall 1.000 but precision 0.49
  (F1 0.657) — dictionary First+Last matching fires on capitalized
  word pairs in real text. In production this category needs a statistical
  NER model or stricter context rules; the trade-off is measured here, not hidden.
- LOCATION recall 0.884 (F1 0.938): bare city mentions
  outside the detector's gazetteer are missed — gazetteer coverage is the lever.
- On the **original** notes the detector fires
  29.8 times per 100 notes — the false-positive
  burden a reviewer would face on real text.

## Extraction results
- 8,427 medication mentions; top:
  lidocaine (671).
- 34,603 affirmed + 10,040
  negated problem mentions (**22.5% negated**); top problem:
  pain (4227).
- Most-negated problem (≥30 mentions): pneumothorax
  (53.3% negated) — negation handling is not optional in
  clinical text; counting mentions without it overstates disease burden.
- **Weak-label evaluation** (corpus keywords/sample_name as indexing labels,
  not gold annotations): note-level keyword agreement
  63.3%, keyword-term recall
  49.9%, extracted mentions supported by keywords
  30.7%. These are agreement proxies
  with stated limits — a gold-standard study would need manual span annotation.

## Deliverables
`note_level.jsonl.gz` (structured record per note), `tables/` (de-id scores,
top medications/problems, negation by problem, specialty summary,
dictionaries), `sample_note_before_after.md` (synthetic-PHI demonstration),
figures, case-study PDF.

## Limits
Rules systems plateau: NAME precision and LOCATION recall show where a
learned NER model is needed. Injected PHI mimics common formats, not every
real-world variant. MTSamples notes are sample transcriptions, not a live
EHR feed. **Not clinical-grade de-identification** — production use requires
expert review, HIPAA Safe Harbor / expert-determination process, and
validation on the target institution's notes.

## Reproduce
```bash
python3 download_data.py && python3 deid.py && python3 extract.py
python3 build_report.py && python3 test_project.py
```
