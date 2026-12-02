"""Offline verification tests for the Clinical NLP project."""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from deid import detect, redact, score
from extract import build_matcher, is_negated, PROBLEMS


def check(cond, msg):
    print(("PASS" if cond else "FAIL"), "-", msg)
    if not cond:
        raise AssertionError(msg)


def cats(spans):
    return {c for _, _, c in spans}


def main():
    fixture = ("PATIENT: John Smith | DOB: 03/14/1962 | MRN: 8841207 | "
               "Phone: (555) 014-2287 | Address: 421 Oak Street, Springfield, IL 62704\n"
               "Mr. Smith is a 94-year-old referred from Springfield. "
               "Seen on March 3, 2024. Contact john.smith42@example.com.")
    spans = detect(fixture)
    check({"NAME", "DATE", "ID", "PHONE", "LOCATION", "AGE90", "EMAIL"} <= cats(spans),
          "detector catches every PHI category in fixture")
    check("John Smith" not in redact(fixture, spans), "redaction removes the name")
    check("94-year-old" not in redact(fixture, spans), "redaction removes age>89")

    # negation rules
    text = "patient denies chest pain but reports cough"
    i = text.index("chest pain")
    check(is_negated(text, i, i + 10), "'denies chest pain' is negated")
    j = text.index("cough")
    check(not is_negated(text, j, j + 5), "clause break stops negation scope")
    t2 = "no evidence of pneumonia"
    check(is_negated(t2, t2.index("pneumonia"), t2.index("pneumonia") + 9),
          "'no evidence of' negates")
    t3 = "pneumonia ruled out"
    check(is_negated(t3, 0, 9), "post-negation 'ruled out' works")
    t4 = "no change in pain"
    check(not is_negated(t4, t4.index("pain"), t4.index("pain") + 4),
          "pseudo-negation 'no change' does not negate")

    pat, lookup = build_matcher(PROBLEMS)
    m = pat.search("history of high blood pressure and dm")
    check(m is not None and lookup[m.group(1).lower()] == "hypertension",
          "synonym matching maps to canonical problem")

    s = json.loads((HERE / "summary.json").read_text())
    check(s["notes_analyzed"] > 4900, "corpus size recorded")
    check(0.85 < s["deid"]["overall"]["f1"] < 0.98, "de-id F1 in plausible range")
    scores = pd.read_csv(HERE / "tables/deid_scores.csv").set_index("category")
    check(scores.loc["OVERALL", "gold"] == s["deid"]["injected_phi"],
          "score table gold count reconciles")
    check(scores.loc["NAME", "recall"] == 1.0, "name recall complete on injected set")
    with gzip.open(HERE / "note_level.jsonl.gz", "rt") as fh:
        first = json.loads(fh.readline())
    check({"medications", "problems_affirmed", "problems_negated"} <= set(first),
          "note-level JSON structure complete")
    for f in ["CASE_STUDY.pdf", "REPORT.md", "DATA_DICTIONARY.md", "README.md",
              "sample_note_before_after.md", "figures/deid_f1_by_category.png",
              "figures/top_medications.png", "figures/negation_rates.png",
              "tables/medication_dictionary.csv"]:
        check((HERE / f).exists(), f"deliverable {f} exists")
    print("\nAll P11 tests passed.")


if __name__ == "__main__":
    main()
