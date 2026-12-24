"""Offline verification tests for the Clinical NLP project."""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from deid import detect, redact, score
from extract import build_matcher, is_negated, PROBLEMS



def cats(spans):
    return {c for _, _, c in spans}

# Converted to pytest: one test per original check() assertion.

def test_01_detector_catches_every_phi_category_in_fixture():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    assert {"NAME", "DATE", "ID", "PHONE", "LOCATION", "AGE90", "EMAIL"} <= cats(spans), "detector catches every PHI category in fixture"

def test_02_redaction_removes_the_name():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    assert "John Smith" not in redact(fixture, spans), "redaction removes the name"

def test_03_redaction_removes_age_89():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    assert "94-year-old" not in redact(fixture, spans), "redaction removes age>89"

def test_04_denies_chest_pain_is_negated():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    assert is_negated(text, i, i + 10), "'denies chest pain' is negated"

def test_05_clause_break_stops_negation_scope():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    assert not is_negated(text, j, j + 5), "clause break stops negation scope"

def test_06_no_evidence_of_negates():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    assert is_negated(t2, t2.index("pneumonia"), t2.index("pneumonia") + 9), "'no evidence of' negates"

def test_07_post_negation_ruled_out_works():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    assert is_negated(t3, 0, 9), "post-negation 'ruled out' works"

def test_08_pseudo_negation_no_change_does_not_negate():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    t4 = "no change in pain"
    assert not is_negated(t4, t4.index("pain"), t4.index("pain") + 4), "pseudo-negation 'no change' does not negate"

def test_09_synonym_matching_maps_to_canonical_problem():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    t4 = "no change in pain"
    pat, lookup = build_matcher(PROBLEMS)
    m = pat.search("history of high blood pressure and dm")
    assert m is not None and lookup[m.group(1).lower()] == "hypertension", "synonym matching maps to canonical problem"

def test_10_corpus_size_recorded():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    t4 = "no change in pain"
    pat, lookup = build_matcher(PROBLEMS)
    m = pat.search("history of high blood pressure and dm")
    s = json.loads((HERE / "summary.json").read_text())
    assert s["notes_analyzed"] > 4900, "corpus size recorded"

def test_11_de_id_f1_in_plausible_range():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    t4 = "no change in pain"
    pat, lookup = build_matcher(PROBLEMS)
    m = pat.search("history of high blood pressure and dm")
    s = json.loads((HERE / "summary.json").read_text())
    assert 0.85 < s["deid"]["overall"]["f1"] < 0.98, "de-id F1 in plausible range"

def test_12_score_table_gold_count_reconciles():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    t4 = "no change in pain"
    pat, lookup = build_matcher(PROBLEMS)
    m = pat.search("history of high blood pressure and dm")
    s = json.loads((HERE / "summary.json").read_text())
    scores = pd.read_csv(HERE / "tables/deid_scores.csv").set_index("category")
    assert scores.loc["OVERALL", "gold"] == s["deid"]["injected_phi"], "score table gold count reconciles"

def test_13_name_recall_complete_on_injected_set():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    t4 = "no change in pain"
    pat, lookup = build_matcher(PROBLEMS)
    m = pat.search("history of high blood pressure and dm")
    s = json.loads((HERE / "summary.json").read_text())
    scores = pd.read_csv(HERE / "tables/deid_scores.csv").set_index("category")
    # Near-complete by construction, not by quality: the detector matches on the
    # same name lists the injector draws from. It is not 1.0 any more because the
    # titled surname is now in the gold too, and a few of those are missed.
    assert scores.loc["NAME", "recall"] > 0.99, "name recall near complete on the injected set"

def test_14_note_level_json_structure_complete():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
                   "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
                   "Mr. Smith is a 94-year-old referred from Springfield. "
                   "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    j = text.index("cough")
    t2 = "no evidence of pneumonia"
    t3 = "pneumonia ruled out"
    t4 = "no change in pain"
    pat, lookup = build_matcher(PROBLEMS)
    m = pat.search("history of high blood pressure and dm")
    s = json.loads((HERE / "summary.json").read_text())
    scores = pd.read_csv(HERE / "tables/deid_scores.csv").set_index("category")
    with gzip.open(HERE / "note_level.jsonl.gz", "rt") as fh:
            first = json.loads(fh.readline())
    assert {"medications", "problems_affirmed", "problems_negated"} <= set(first), "note-level JSON structure complete"


# --- how the de-identification score is built ----------------------------
# The score is high because the detector is matched to the injector. These
# tests keep that visible: the first two check the construction itself, the
# rest check that the write-ups still say so.

def test_15_titled_surname_is_labelled_in_the_gold():
    import random
    import deid
    rng = random.Random(deid.SEED)
    note = "The patient returns for follow-up. No acute distress. Discharged home."
    for _ in range(40):
        injected, gold = deid.inject(note, rng)
        names = [injected[s:e] for s, e, c in gold if c == "NAME"]
        assert len(names) == 2, (
            "each note carries two gold names: the header's full name and the "
            "titled surname. Leaving the second out scored correct redactions "
            "as false positives and put NAME precision at 0.49")
        for title in ("Mr.", "Mrs.", "Ms."):
            if title in injected:
                after = injected.split(title + " ", 1)[1].split()[0]
                assert after in names, f"{title} {after} is in the gold"
                break


def test_16_detector_name_lists_are_the_injected_ones():
    import deid
    assert deid.FIRST_SET == set(deid.FIRST) and deid.LAST_SET == set(deid.LAST), (
        "the detector matches on the lists the injector draws from, so NAME "
        "recall is near 1.000 by construction; the write-ups must say so")
    assert deid.GAZETTEER <= {city for city, _ in deid.CITIES}, (
        "the gazetteer is a subset of the injected cities")


def test_17_name_precision_is_no_longer_the_labelling_artefact():
    scores = pd.read_csv(HERE / "tables" / "deid_scores.csv").set_index("category")
    assert scores.loc["NAME", "precision"] > 0.9, (
        "NAME precision was 0.49 only because the titled surname was not in the "
        "gold; if it drops back, the injector has regressed")


def test_18_open_world_detections_are_reported_by_category():
    results = json.loads((HERE / "deid_results.json").read_text())
    by_cat = results["original_detections_by_category"]
    assert sum(by_cat.values()) == results["original_text_detections"]
    assert {"DATE", "NAME"} <= set(by_cat), (
        "the detector's behaviour on the notes as published is the only "
        "open-world signal here and is reported per category")


def test_19_the_write_ups_state_the_construction():
    for name in ("README.md", "REPORT.md"):
        text = (HERE / name).read_text().lower()
        assert "inject" in text, f"{name} says the scored PHI is injected"
        assert "real clinical notes" not in text or "injected" in text, (
            f"{name} must not present the score as measured on real PHI")
