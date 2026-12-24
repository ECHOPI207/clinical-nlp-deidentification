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
51,633 instances. A regex + dictionary + context detector was scored
span-by-span. Extraction uses a 255-drug
dictionary validated against the RxNorm API
(250 with RxCUIs), a
150-condition dictionary with synonyms, and
NegEx-style negation rules. Output: one JSON record per note.

## De-identification results

**Read the score with its construction in mind.** The notes are real, the PHI
is not: every scored instance was injected into them by `deid.py`, and the
detector matches the same name lists, the same city gazetteer and the same
date, phone and ID formats the injector draws from. Recall near 1.000 is what
that design produces. These numbers say the pipeline is wired correctly
end to end. They are not evidence of how it would de-identify real PHI, and
they are not comparable with numbers from a gold-standard corpus.

- **Overall precision 0.971, recall 0.966, F1 0.968**
  on 51,633 injected instances.
- EMAIL, ID and PHONE score F1 1.000; AGE90 F1 0.996 with spelled-out ages
  included; DATE recall 1.000, precision 0.892, where most of the extra
  detections are date-like strings already in the source notes.
- NAME precision 0.978, recall 0.998
  (F1 0.988). This used to read 0.490. The injector wrote a titled
  surname — "Mr. Smith" — into every note and left it out of the gold, so the
  detector was marked wrong once per note for redacting a name. Labelling it,
  which is what it is, moved the category from F1 0.657 to 0.988
  without changing a line of the detector.
- LOCATION recall 0.884 (F1 0.938): bare city mentions
  outside the detector's gazetteer are missed — gazetteer coverage is the lever,
  and this is the one category where the closed world is visibly leaky.
- **On the notes as published**, with nothing injected, the detector fires
  1,480 times across 4,966 notes
  (29.8 per 100): DATE 1,203, NAME 213, AGE90 42, LOCATION 20, PHONE 2. That
  is the only open-world measurement here, and it does not split cleanly into
  right and wrong. MTSamples is already de-identified, yet the dates and the
  ages over 89 are Safe Harbor identifiers that survived in it; the NAME hits
  are mostly the lexicon firing on ordinary capitalised words. Without span
  annotation on this corpus, that split cannot be settled here.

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
The evaluation is closed-world: the detector is scored against PHI drawn
from the lists it matches on, so it cannot discover what those lists do not
contain, and the headline F1 would not survive a gold-standard corpus such as
n2c2 2014. There is no comparison against an established de-identifier
(Presidio, Philter), and a span counts as found on any overlap, which is
lenient. LOCATION recall is the one number here that an honest reader can use
as a ceiling. Injected PHI mimics common formats, not every real-world variant. MTSamples notes are sample transcriptions, not a live
EHR feed. **Not clinical-grade de-identification** — production use requires
expert review, HIPAA Safe Harbor / expert-determination process, and
validation on the target institution's notes.

## Reproduce
```bash
python3 download_data.py && python3 deid.py && python3 extract.py
python3 build_report.py && python3 test_project.py
```
