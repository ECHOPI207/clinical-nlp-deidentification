# Clinical NLP: De-identification & Extraction

[![CI](https://github.com/ECHOPI207/clinical-nlp-deidentification/actions/workflows/ci.yml/badge.svg)](https://github.com/ECHOPI207/clinical-nlp-deidentification/actions/workflows/ci.yml)

Rule and lexicon de-identification of 4,966 real clinical notes, scored against PHI this repository injects into them.

## What it does
Rule+lexicon de-identification of MTSamples clinical notes, medication extraction validated against RxNorm, and problem extraction with negation detection.

## Key results (executed)
- De-identification **F1 0.968** (precision 0.971, recall 0.966) over 51,633 injected instances. Read it with its construction in mind: the detector matches the same name lists, city gazetteer and date, phone and ID formats the injector draws from, so recall near 1.000 is what that design produces. The number says the pipeline is wired correctly, not that it would de-identify real PHI, and it is not comparable with a gold-standard corpus such as n2c2 2014.
- LOCATION recall 0.884 is the one category the closed world does not cover: bare city mentions outside the gazetteer are missed. That is the honest ceiling here.
- On the notes as published, with nothing injected, the detector fires 1,480 times across 4,966 notes (29.8 per 100): DATE 1,203, NAME 213, AGE90 42, LOCATION 20, PHONE 2. MTSamples is already de-identified, so the dates and the ages over 89 are Safe Harbor identifiers that survived in it, while most NAME hits are the lexicon firing on ordinary capitalised words. Settling that split would need span annotation this corpus does not have.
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
