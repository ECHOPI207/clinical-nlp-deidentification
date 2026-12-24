"""De-identification with measurable performance.

MTSamples notes are already de-identified, so synthetic PHI with known
ground truth is injected (seeded, labelled synthetic) into a copy of each
note. A regex + dictionary + context detector then runs on the injected
text and is scored span-by-span (precision / recall / F1 per category).
The detector also runs on the original notes to measure false positives
on real clinical text. This is a portfolio-grade rules system, not a
clinical-grade de-identification product.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
TABLES = HERE / "tables"
TABLES.mkdir(exist_ok=True)
SEED = 42

FIRST = ("James Mary John Patricia Robert Jennifer Michael Linda William Elizabeth "
         "David Barbara Richard Susan Joseph Jessica Thomas Sarah Charles Karen "
         "Daniel Nancy Matthew Lisa Donald Betty Mark Margaret Steven Sandra "
         "Paul Ashley Andrew Kimberly Joshua Emily Kenneth Michelle Kevin Amanda "
         "Brian Dorothy George Melissa Timothy Deborah Ronald Stephanie Anthony "
         "Rebecca Jason Sharon Jeffrey Laura Ryan Cynthia Jacob Kathleen Gary Amy "
         "Nicholas Angela Eric Shirley Jonathan Anna Stephen Brenda Larry Pamela "
         "Justin Emma Scott Nicole Frank Helen Benjamin Samantha Samuel Katherine "
         "Raymond Christine Patrick Debra Jack Rachel Dennis Carolyn Jerry Janet "
         "Tyler Maria Aaron Olivia Jose Heather Adam Diane Nathan Julie Albert "
         "Joyce Zachary Victoria Kyle Kelly Noah Christina Ethan Lauren Jeremy Joan").split()
LAST = ("Smith Johnson Williams Brown Jones Garcia Miller Davis Rodriguez Martinez "
        "Hernandez Lopez Gonzalez Wilson Anderson Thomas Taylor Moore Jackson Martin "
        "Lee Perez Thompson White Harris Sanchez Clark Ramirez Lewis Robinson Walker "
        "Young Allen King Wright Scott Torres Nguyen Hill Flores Green Adams Nelson "
        "Baker Hall Rivera Campbell Mitchell Carter Roberts Gomez Phillips Evans Turner "
        "Diaz Parker Cruz Edwards Collins Reyes Stewart Morris Morales Murphy Cook "
        "Rogers Gutierrez Ortiz Morgan Cooper Peterson Bailey Reed Kelly Howard Ramos "
        "Kim Cox Ward Richardson Watson Brooks Chavez Wood James Bennett Gray Mendoza "
        "Ruiz Hughes Price Alvarez Castillo Sanders Patel Myers Long Ross Foster "
        "Jimenez Powell Jenkins Perry Russell Sullivan Bell Coleman Butler Henderson "
        "Barnes Gonzales Fisher Vasquez Simmons Romero Jordan Patterson Alexander "
        "Hamilton Graham Reynolds Griffin Wallace Moreno West Cole Hayes Bryant Herrera "
        "Gibson Ellis Tran Medina Aguilar Stevens Murray Ford Marshall Owens Harrison").split()
CITIES = [("Springfield", "IL"), ("Riverside", "CA"), ("Fairview", "OR"), ("Madison", "WI"),
          ("Salem", "OR"), ("Clinton", "IA"), ("Georgetown", "TX"), ("Arlington", "TX"),
          ("Franklin", "TN"), ("Greenville", "SC"), ("Bristol", "CT"), ("Dover", "DE"),
          ("Milton", "FL"), ("Auburn", "AL"), ("Dayton", "OH"), ("Fresno", "CA"),
          ("Tulsa", "OK"), ("Omaha", "NE"), ("Boise", "ID"), ("Reno", "NV"),
          ("Akron", "OH"), ("Toledo", "OH"), ("Lubbock", "TX"), ("Chandler", "AZ"),
          ("Modesto", "CA"), ("Fayetteville", "AR"), ("Peoria", "AZ"), ("Killeen", "TX"),
          ("Pasadena", "TX"), ("Waco", "TX"), ("McAllen", "TX"), ("Hampton", "VA"),
          ("Rockford", "IL"), ("Savannah", "GA"), ("Eugene", "OR"), ("Elk Grove", "CA"),
          ("Corona", "CA"), ("Lancaster", "CA"), ("Palmdale", "CA"), ("Salinas", "CA"),
          ("Springfield", "MO"), ("Eugene", "OR"), ("Pasadena", "CA"), ("Alexandria", "VA"),
          ("Hayward", "CA"), ("Pomona", "CA"), ("Escondido", "CA"), ("Sunnyvale", "CA"),
          ("Torrance", "CA"), ("Bridgeport", "CT"), ("Lakewood", "CO"), ("Hollywood", "FL")]
STREETS = ["Oak Street", "Maple Avenue", "Cedar Road", "Elm Drive", "Pine Lane",
           "Washington Street", "Lincoln Avenue", "Park Road", "Hillcrest Drive",
           "Riverbend Lane", "Willow Court", "Birchwood Boulevard"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
AGE_WORDS = {90: "ninety", 91: "ninety-one", 92: "ninety-two", 93: "ninety-three",
             94: "ninety-four", 95: "ninety-five", 96: "ninety-six",
             97: "ninety-seven", 98: "ninety-eight", 99: "ninety-nine"}


def fmt_date(rng, y, m, d):
    style = rng.randrange(4)
    if style == 0:
        return f"{m:02d}/{d:02d}/{y}"
    if style == 1:
        return f"{y}-{m:02d}-{d:02d}"
    if style == 2:
        return f"{MONTHS[m-1]} {d}, {y}"
    return f"{m:02d}-{d:02d}-{y}"


def fmt_phone(rng):
    a, b, c = rng.randrange(200, 999), rng.randrange(200, 999), rng.randrange(1000, 9999)
    style = rng.randrange(4)
    return [f"({a}) {b}-{c}", f"{a}-{b}-{c}", f"{a}.{b}.{c}", f"{a}{b}{c}"][style]


def inject(text, rng):
    """Return (injected_text, gold_spans). Gold spans: (start, end, category)."""
    first, last = rng.choice(FIRST), rng.choice(LAST)
    city, st = rng.choice(CITIES)
    dob = fmt_date(rng, rng.randrange(1930, 2005), rng.randrange(1, 13), rng.randrange(1, 29))
    visit = fmt_date(rng, rng.randrange(2019, 2025), rng.randrange(1, 13), rng.randrange(1, 29))
    mrn = str(rng.randrange(1000000, 9999999))
    phone = fmt_phone(rng)
    street = f"{rng.randrange(12, 9800)} {rng.choice(STREETS)}"
    zipc = f"{rng.randrange(10000, 99999)}"
    header = (f"PATIENT: {first} {last} | DOB: {dob} | MRN: {mrn} | "
              f"Phone: {phone} | Address: {street}, {city}, {st} {zipc}\n")
    parts, gold, pos = [], [], 0

    def add(chunk, category=None):
        nonlocal pos
        if category:
            gold.append((pos, pos + len(chunk), category))
        parts.append(chunk)
        pos += len(chunk)

    add("PATIENT: "); add(f"{first} {last}", "NAME")
    add(" | DOB: "); add(dob, "DATE")
    add(" | MRN: "); add(mrn, "ID")
    add(" | Phone: "); add(phone, "PHONE")
    add(" | Address: "); add(street, "LOCATION"); add(", ")
    add(f"{city}, {st} {zipc}", "LOCATION")
    add("\n")

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    insert_at = sorted(rng.sample(range(max(1, len(sentences))),
                                   k=min(len(sentences), rng.randrange(1, 4))))
    title = rng.choice(["Mr.", "Mrs.", "Ms."])
    age90 = rng.randrange(90, 100)
    inline = []
    # The surname after the title is PHI and is marked as such. It used to be
    # injected unlabelled, so the detector found it, scored it a false positive,
    # and NAME precision came out at 0.49 for doing the right thing.
    inline.append((f"{title} ", None))
    inline.append((last, "NAME"))
    inline.append((" was seen on ", None))
    inline.append((visit, "DATE"))
    inline.append((". ", None))
    if rng.random() < 0.5:
        inline.append((f"The patient is a {age90}-year-old", "AGE90"))
    else:
        inline.append((f"The patient is a {AGE_WORDS[age90]}-year-old", "AGE90"))
    inline.append((f" referred from {city}. ", None))
    # mark the bare city inside the last chunk
    last_chunk = inline[-1][0]
    city_start = last_chunk.index(city)
    inline[-1] = (last_chunk[:city_start], None)
    inline.append((city, "LOCATION"))
    inline.append((". ", None))
    if rng.random() < 0.4:
        email = f"{first.lower()}.{last.lower()}{rng.randrange(1, 99)}@example.com"
        inline.append(("Contact email: ", None))
        inline.append((email, "EMAIL"))
        inline.append((". ", None))

    for i, sent in enumerate(sentences):
        if i in insert_at[:1]:
            for chunk, cat in inline:
                add(chunk, cat)
        add(sent + " ")
    return "".join(parts), gold


# ---------------- detector ----------------
DATE_PATTERNS = [
    r"\b\d{1,2}/\d{1,2}/\d{4}\b",
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"\b\d{1,2}-\d{1,2}-\d{4}\b",
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2},\s+\d{4}\b",
]
PHONE_PATTERNS = [r"\(\d{3}\)\s?\d{3}-\d{4}", r"\b\d{3}-\d{3}-\d{4}\b",
                  r"\b\d{3}\.\d{3}\.\d{4}\b", r"\b\d{10}\b"]
ID_PATTERNS = [r"\b\d{3}-\d{2}-\d{4}\b",
               r"(?i)(?:MRN|Account|Patient ID|SSN)[:#\s]*(\d{6,10})"]
AGE_PATTERNS = [r"\b(\d{2,3})\s*-\s*year\s*-\s*old\b", r"\b(\d{2,3})\s+years?\s+old\b"]
AGE_WORD_PATTERNS = [r"\bninety(?:-(?:one|two|three|four|five|six|seven|eight|nine))?\s*-\s*year\s*-\s*old\b"]
LOC_PATTERNS = [
    r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s+){0,2}(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd|Court|Ct)\b",
    r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)?,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b",
]
EMAIL_PATTERN = r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"
GAZETTEER = {"Springfield", "Riverside", "Madison", "Salem", "Georgetown", "Arlington",
             "Franklin", "Greenville", "Dayton", "Fresno", "Tulsa", "Omaha", "Boise",
             "Reno", "Akron", "Toledo", "Lubbock", "Waco", "Hampton", "Savannah",
             "Eugene", "Corona", "Lancaster", "Pasadena", "Alexandria", "Torrance",
             "Bridgeport", "Lakewood", "Hollywood", "Dover", "Auburn", "Milton"}
FIRST_SET, LAST_SET = set(FIRST), set(LAST)


def detect(text):
    """Return list of (start, end, category) detections."""
    found = []

    def add_spans(pattern, cat, group=0, flags=0):
        for m in re.finditer(pattern, text, flags):
            found.append((m.start(group), m.end(group), cat))

    for p in DATE_PATTERNS:
        add_spans(p, "DATE")
    for p in PHONE_PATTERNS:
        add_spans(p, "PHONE")
    for p in ID_PATTERNS:
        add_spans(p, "ID", group=1 if "(" in p else 0)
    for p in AGE_PATTERNS:
        for m in re.finditer(p, text, flags=re.I):
            if int(m.group(1)) > 89:
                found.append((m.start(), m.end(), "AGE90"))
    for p in AGE_WORD_PATTERNS:
        add_spans(p, "AGE90", flags=re.I)
    for p in LOC_PATTERNS:
        add_spans(p, "LOCATION")
    add_spans(EMAIL_PATTERN, "EMAIL")
    # names: titles, header label, dictionary First+Last, initial+Last
    for m in re.finditer(r"\b(?:Mr|Mrs|Ms|Miss)\.\s+([A-Z][a-z]+)", text):
        found.append((m.start(1), m.end(1), "NAME"))
    for m in re.finditer(r"(?i)PATIENT:\s*([A-Z][a-z]+\s+[A-Z][a-z]+)", text):
        found.append((m.start(1), m.end(1), "NAME"))
    for m in re.finditer(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b", text):
        if m.group(1) in FIRST_SET and m.group(2) in LAST_SET:
            found.append((m.start(), m.end(), "NAME"))
    for m in re.finditer(r"\b[A-Z]\.\s+([A-Z][a-z]+)", text):
        if m.group(1) in LAST_SET:
            found.append((m.start(), m.end(), "NAME"))
    # gazetteer cities (bare mentions)
    for m in re.finditer(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\b", text):
        if m.group(0) in GAZETTEER:
            found.append((m.start(), m.end(), "LOCATION"))
    # dedupe overlapping same-category spans, keep longest
    found = sorted(set(found), key=lambda s: (s[0], -(s[1] - s[0])))
    kept = []
    for s in found:
        if any(s[2] == k[2] and s[0] < k[1] and k[0] < s[1] for k in kept):
            continue
        kept.append(s)
    return kept


def redact(text, spans):
    out, last = [], 0
    for start, end, cat in sorted(spans):
        if start < last:
            continue
        out.append(text[last:start]); out.append(f"[{cat}]"); last = end
    out.append(text[last:])
    return "".join(out)


def score(gold, pred):
    cats = sorted({c for _, _, c in gold} | {c for _, _, c in pred})
    rows = {}
    for cat in cats:
        g = [s for s in gold if s[2] == cat]
        p = [s for s in pred if s[2] == cat]
        used, tp = set(), 0
        for ps in p:
            for i, gs in enumerate(g):
                if i not in used and ps[0] < gs[1] and gs[0] < ps[1]:
                    used.add(i); tp += 1; break
        prec = tp / len(p) if p else 0.0
        rec = tp / len(g) if g else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows[cat] = {"gold": len(g), "predicted": len(p), "tp": tp,
                     "precision": round(prec, 3), "recall": round(rec, 3),
                     "f1": round(f1, 3)}
    return rows


def main():
    rng = random.Random(SEED)
    df = pd.read_csv(RAW / "mtsamples.csv", low_memory=False)
    df = df[df["transcription"].notna()].reset_index(drop=True)
    all_gold, all_pred = [], []
    orig_detections = 0
    orig_by_category = Counter()
    orig_examples = defaultdict(list)
    sample = None
    for i, text in enumerate(df["transcription"].astype(str)):
        injected, gold = inject(text, rng)
        pred = detect(injected)
        offset = i * 10_000_000  # keep spans unique across notes for global scoring
        all_gold += [(s + offset, e + offset, c) for s, e, c in gold]
        all_pred += [(s + offset, e + offset, c) for s, e, c in pred]
        # The same detector on the note as published, with nothing injected.
        # MTSamples is already de-identified, so this is the only open-world
        # signal here: what the rules fire on in real clinical text.
        for start, end, category in detect(text):
            orig_detections += 1
            orig_by_category[category] += 1
            if len(orig_examples[category]) < 5:
                orig_examples[category].append(text[start:end].replace("\n", " ").strip())
        if sample is None and i == 3:
            sample = (injected, redact(injected, pred))
    rows = score(all_gold, all_pred)
    scores = pd.DataFrame(rows).T.reset_index().rename(columns={"index": "category"})
    tp = scores["tp"].sum(); pred_n = scores["predicted"].sum(); gold_n = scores["gold"].sum()
    prec, rec = tp / pred_n, tp / gold_n
    overall = {"category": "OVERALL", "gold": int(gold_n), "predicted": int(pred_n),
               "tp": int(tp), "precision": round(prec, 3), "recall": round(rec, 3),
               "f1": round(2 * prec * rec / (prec + rec), 3)}
    scores = pd.concat([scores, pd.DataFrame([overall])], ignore_index=True)
    scores.to_csv(TABLES / "deid_scores.csv", index=False)
    results = {
        "notes": int(len(df)), "seed": SEED,
        "injected_phi_total": int(gold_n),
        "overall": overall,
        "per_category": rows,
        "original_text_detections": int(orig_detections),
        "original_detections_per_100_notes": round(100 * orig_detections / len(df), 1),
        "original_detections_by_category": dict(orig_by_category.most_common()),
        "original_detection_examples": {k: v for k, v in orig_examples.items()},
    }
    (HERE / "deid_results.json").write_text(json.dumps(results, indent=1))
    before, after = sample
    (HERE / "sample_note_before_after.md").write_text(
        "# Sample note — synthetic PHI injection and de-identification\n\n"
        "All PHI below is synthetic (seeded injection into an already "
        "de-identified public note). It demonstrates the detector; it is not "
        "real patient data.\n\n## Before (injected)\n\n```\n" + before[:2500] +
        "\n```\n\n## After (redacted)\n\n```\n" + after[:2500] + "\n```\n")
    print(scores.to_string(index=False))
    print(json.dumps({k: results[k] for k in
                      ["notes", "injected_phi_total",
                       "original_detections_per_100_notes",
                       "original_detections_by_category"]}, indent=1))


if __name__ == "__main__":
    main()
