"""Build P11 figures, summary.json, report, dictionary and case-study PDF."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

HERE = Path(__file__).parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
NAVY, TEAL, GREY, RUST = "#14304d", "#1b7f7a", "#5a6b7a", "#b4552d"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=200); plt.close(fig)


def main():
    deid = json.loads((HERE / "deid_results.json").read_text())
    ext = json.loads((HERE / "extract_results.json").read_text())
    src = json.loads((HERE / "data/raw/SOURCE.json").read_text())
    scores = pd.read_csv(HERE / "tables/deid_scores.csv")
    meds = pd.read_csv(HERE / "tables/top_medications.csv")
    probs = pd.read_csv(HERE / "tables/top_problems.csv")
    neg = pd.read_csv(HERE / "tables/negation_by_problem.csv")
    spec = pd.read_csv(HERE / "tables/by_specialty.csv")

    cats = scores[scores["category"] != "OVERALL"].sort_values("f1")
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = range(len(cats))
    ax.barh([i + 0.22 for i in x], cats["precision"], height=0.4, color=GREY, label="Precision")
    ax.barh([i - 0.22 for i in x], cats["recall"], height=0.4, color=TEAL, label="Recall")
    for i, f1 in enumerate(cats["f1"]):
        ax.text(1.01, i, f"F1 {f1}", va="center", fontsize=8.5)
    ax.set_yticks(list(x)); ax.set_yticklabels(cats["category"])
    ax.set_xlim(0, 1.18); ax.set_xlabel("score")
    ax.set_title("De-identification precision / recall by PHI category", loc="left",
                 fontweight="bold")
    # Below the axes: the F1 labels sit at x=1.01 on every row, so a legend in
    # any corner lands on one of them.
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.spines[["top", "right"]].set_visible(False); save(fig, "deid_f1_by_category.png")

    for frame, col, name, title in [
            (meds.head(15).sort_values("mentions"), "medication", "top_medications.png",
             "Top extracted medications"),
            (probs.head(15).sort_values("mentions"), "problem", "top_problems.png",
             "Top extracted problems (affirmed + negated)")]:
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        ax.barh(frame[col], frame["mentions"], color=TEAL)
        ax.set_title(title, loc="left", fontweight="bold"); ax.set_xlabel("mentions")
        ax.spines[["top", "right"]].set_visible(False); save(fig, name)

    nd = neg.sort_values("negated_pct").tail(12)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.barh(nd["problem"], nd["negated_pct"], color=RUST)
    ax.set_title("Most-negated problems (% of mentions negated)", loc="left",
                 fontweight="bold")
    ax.set_xlabel("negated %")
    ax.spines[["top", "right"]].set_visible(False); save(fig, "negation_rates.png")

    summary = {
        "dataset": "MTSamples medical transcriptions (CC0)",
        "notes_analyzed": deid["notes"],
        "deid": {"injected_phi": deid["injected_phi_total"],
                 "overall": deid["overall"], "per_category": deid["per_category"],
                 "original_detections_per_100_notes": deid["original_detections_per_100_notes"],
                 "original_detections_by_category": deid["original_detections_by_category"]},
        "extraction": ext,
        "source": src,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    o = deid["overall"]; w = ext["weak_label_eval"]
    name_row = scores.set_index("category").loc["NAME"]
    loc_row = scores.set_index("category").loc["LOCATION"]
    top_neg = neg.iloc[0]
    orig_breakdown = ", ".join(
        f"{cat} {n:,}" for cat, n in deid["original_detections_by_category"].items())

    report = f"""# Clinical NLP: De-identification & Extraction — report

## Question
Can a transparent rules pipeline (regex + dictionaries + context) remove PHI
from clinical notes and turn the text into structured problems, medications
and negations — with performance measured, not asserted?

## Data and method
MTSamples medical transcriptions (CC0): {deid['notes']:,} notes with text
across {spec.shape[0]} specialties. The corpus is already de-identified, so
**synthetic PHI with known ground truth was injected** (seed {deid['seed']}:
names, dates in four formats, MRNs, phones in four formats, street addresses,
cities, ages over 89 numeric and spelled out, emails) —
{o['gold']:,} instances. A regex + dictionary + context detector was scored
span-by-span. Extraction uses a {ext['medication_dictionary_size']}-drug
dictionary validated against the RxNorm API
({ext['rxnorm_validated']} with RxCUIs), a
{ext['problem_dictionary_size']}-condition dictionary with synonyms, and
NegEx-style negation rules. Output: one JSON record per note.

## De-identification results

**Read the score with its construction in mind.** The notes are real, the PHI
is not: every scored instance was injected into them by `deid.py`, and the
detector matches the same name lists, the same city gazetteer and the same
date, phone and ID formats the injector draws from. Recall near 1.000 is what
that design produces. These numbers say the pipeline is wired correctly
end to end. They are not evidence of how it would de-identify real PHI, and
they are not comparable with numbers from a gold-standard corpus.

- **Overall precision {o['precision']}, recall {o['recall']}, F1 {o['f1']}**
  on {o['gold']:,} injected instances.
- EMAIL, ID and PHONE score F1 1.000; AGE90 F1 0.996 with spelled-out ages
  included; DATE recall 1.000, precision 0.892, where most of the extra
  detections are date-like strings already in the source notes.
- NAME precision {name_row['precision']}, recall {name_row['recall']}
  (F1 {name_row['f1']}). This used to read 0.490. The injector wrote a titled
  surname — "Mr. Smith" — into every note and left it out of the gold, so the
  detector was marked wrong once per note for redacting a name. Labelling it,
  which is what it is, moved the category from F1 0.657 to {name_row['f1']}
  without changing a line of the detector.
- LOCATION recall {loc_row['recall']} (F1 {loc_row['f1']}): bare city mentions
  outside the detector's gazetteer are missed — gazetteer coverage is the lever,
  and this is the one category where the closed world is visibly leaky.
- **On the notes as published**, with nothing injected, the detector fires
  {deid['original_text_detections']:,} times across {deid['notes']:,} notes
  ({deid['original_detections_per_100_notes']} per 100): {orig_breakdown}. That
  is the only open-world measurement here, and it does not split cleanly into
  right and wrong. MTSamples is already de-identified, yet the dates and the
  ages over 89 are Safe Harbor identifiers that survived in it; the NAME hits
  are mostly the lexicon firing on ordinary capitalised words. Without span
  annotation on this corpus, that split cannot be settled here.

## Extraction results
- {ext['medication_mentions']:,} medication mentions; top:
  {ext['top_medication']['medication']} ({ext['top_medication']['mentions']}).
- {ext['problem_mentions_affirmed']:,} affirmed + {ext['problem_mentions_negated']:,}
  negated problem mentions (**{ext['negated_share_pct']}% negated**); top problem:
  {ext['top_problem']['problem']} ({ext['top_problem']['mentions']}).
- Most-negated problem (≥30 mentions): {top_neg['problem']}
  ({top_neg['negated_pct']}% negated) — negation handling is not optional in
  clinical text; counting mentions without it overstates disease burden.
- **Weak-label evaluation** (corpus keywords/sample_name as indexing labels,
  not gold annotations): note-level keyword agreement
  {w['note_level_keyword_hit_pct']}%, keyword-term recall
  {w['keyword_term_recall_pct']}%, extracted mentions supported by keywords
  {w['extracted_mention_keyword_support_pct']}%. These are agreement proxies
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
"""
    (HERE / "REPORT.md").write_text(report)

    dictionary = """# Data dictionary — Clinical NLP (P11)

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
"""
    (HERE / "DATA_DICTIONARY.md").write_text(dictionary)

    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], textColor=colors.HexColor(NAVY), fontSize=17)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor(NAVY))
    body = ParagraphStyle("b", parent=styles["BodyText"], leading=15)
    doc = SimpleDocTemplate(str(HERE / "CASE_STUDY.pdf"), pagesize=A4,
                            leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="Clinical NLP — Case Study", author="")
    story = [Paragraph("Clinical NLP: De-identification & Extraction", title),
             Paragraph("Biomedical Informatics portfolio — case study", body), Spacer(1, 8),
             Paragraph("Question", h2),
             Paragraph("Can a transparent rules pipeline remove PHI from clinical notes "
                       "and structure problems, medications and negations — with "
                       "performance measured, not asserted?", body),
             Paragraph("Method", h2),
             Paragraph(f"{deid['notes']:,} MTSamples notes (CC0). Synthetic PHI with known "
                       f"ground truth injected ({o['gold']:,} instances, seeded); regex + "
                       "dictionary + context detector scored per category. Extraction: "
                       f"RxNorm-validated drug dictionary ({ext['rxnorm_validated']} RxCUIs), "
                       f"{ext['problem_dictionary_size']}-condition dictionary, NegEx-style "
                       "negation. Weak-label evaluation against corpus keywords, labelled "
                       "as such.", body),
             Paragraph("Findings", h2),
             Paragraph(f"De-identification <b>F1 {o['f1']}</b> (precision {o['precision']}, "
                       f"recall {o['recall']}) against PHI this repository injects "
                       "itself, from the same lists the detector matches on, so recall "
                       "near 1.000 is what the design produces rather than a measure of "
                       "real-world performance. LOCATION recall "
                       f"{loc_row['recall']} is gazetteer-bound and is the honest ceiling "
                       f"here. On the notes as published the detector fires "
                       f"{deid['original_detections_per_100_notes']} times per 100, part "
                       "residual Safe Harbor identifiers, part lexicon over-fire. "
                       "Extraction: "
                       f"{ext['medication_mentions']:,} medication and "
                       f"{ext['problem_mentions_affirmed'] + ext['problem_mentions_negated']:,} "
                       f"problem mentions, {ext['negated_share_pct']}% negated — negation "
                       "handling changes the clinical picture.", body)]
    tdata = [["Category", "Gold", "Precision", "Recall", "F1"]]
    for _, r in scores.iterrows():
        tdata.append([r["category"], f"{int(r['gold']):,}", f"{r['precision']}",
                      f"{r['recall']}", f"{r['f1']}"])
    tt = Table(tdata, colWidths=[3.5 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm])
    tt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(GREY)),
                            ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    story += [Spacer(1, 6), tt, Spacer(1, 10),
              Image(str(FIG / "deid_f1_by_category.png"), width=15 * cm, height=7.7 * cm),
              Image(str(FIG / "negation_rates.png"), width=15 * cm, height=8.1 * cm),
              Paragraph("What this proves", h2),
              Paragraph("Measurable clinical NLP: ground-truth de-identification scoring "
                        "by category, terminology-grounded extraction (RxNorm), negation "
                        "awareness, structured per-note output, and honest weak-label "
                        "evaluation with failure modes named.", body),
              Paragraph("Limits", h2),
              Paragraph("Rules plateau at NAME precision and gazetteer-bound LOCATION "
                        "recall; injected PHI covers common formats, not all variants; "
                        "sample transcriptions, not a live EHR feed. Not clinical-grade "
                        "de-identification — production needs expert review and "
                        "institutional validation.", body),
              Paragraph("Reproduce", h2),
              Paragraph("python3 download_data.py → python3 deid.py → python3 extract.py → "
                        "python3 build_report.py → python3 test_project.py", body)]
    doc.build(story)
    print("built figures, summary.json, REPORT.md, DATA_DICTIONARY.md, CASE_STUDY.pdf")


if __name__ == "__main__":
    main()
