# Clinical NLP: De-identification & Extraction

[![CI](https://github.com/ECHOPI207/clinical-nlp-deidentification/actions/workflows/ci.yml/badge.svg)](https://github.com/ECHOPI207/clinical-nlp-deidentification/actions/workflows/ci.yml)

De-identification at F1 0.917 on 4,966 real clinical notes — with the weak category named, not averaged away.

## What it does
Rule+lexicon de-identification of MTSamples clinical notes, medication extraction validated against RxNorm, and problem extraction with negation detection.

## Key results (executed)
- De-identification **F1 0.917**; weakest category NAME (precision 0.490) — named explicitly.
- 8,427 medication mentions; 250 drugs RxNorm-validated.
- 44,643 problem mentions, 22.5% negated.

## Reproduce
```bash
pip install -r requirements.txt
python download_data.py   # MTSamples -> data/
python deid.py            # de-identification + scoring
python extract.py         # medications + problems
python test_project.py
```

---

**Author:** Mohamed Mostafa Mohamed — Health & Biomedical Informatics
**Portfolio:** https://echopi207.github.io/biomedical-informatics-portfolio/
