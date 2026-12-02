"""Clinical extraction: medications, problems, and negation.

Medications: curated generic/brand list validated against the public
RxNorm API (RxCUI stored per drug). Problems: curated condition dictionary
with synonyms/abbreviations. Negation: NegEx-style trigger rules with a
token window and clause boundaries. Evaluation uses the corpus's own
keywords/sample_name fields as WEAK labels and is labelled as such.
"""
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
TABLES = HERE / "tables"
TABLES.mkdir(exist_ok=True)

MEDICATIONS = """metformin lisinopril amlodipine atorvastatin simvastatin rosuvastatin
pravastatin losartan valsartan metoprolol atenolol carvedilol furosemide
hydrochlorothiazide spironolactone insulin glipizide glyburide glimepiride
sitagliptin empagliflozin dapagliflozin gabapentin pregabalin tramadol
oxycodone hydrocodone morphine acetaminophen ibuprofen naproxen aspirin
clopidogrel warfarin apixaban rivaroxaban heparin enoxaparin omeprazole
pantoprazole famotidine levothyroxine prednisone methylprednisolone
dexamethasone albuterol fluticasone budesonide tiotropium montelukast
amoxicillin azithromycin ciprofloxacin levofloxacin cephalexin doxycycline
metronidazole vancomycin ceftriaxone piperacillin sulfamethoxazole
sertraline fluoxetine citalopram escitalopram venlafaxine duloxetine
amitriptyline trazodone alprazolam lorazepam clonazepam zolpidem
haloperidol risperidone quetiapine olanzapine lithium valproate lamotrigine
levetiracetam phenytoin carbamazepine topiramate donepezil memantine
tamsulosin finasteride oxybutynin sildenafil allopurinol colchicine
methotrexate hydroxychloroquine cyclobenzaprine tizanidine lidocaine
nitroglycerin isosorbide digoxin amiodarone diltiazem verapamil hydralazine
clonidine prazosin terazosin benazepril enalapril ramipril candesartan
irbesartan olmesartan nebivolol bisoprolol propranolol labetalol nifedipine
felodipine ezetimibe fenofibrate gemfibrozil niacin cholestyramine
januvia lipitor zocor crestor norvasc prinivil zestril cozaar diovan lopressor
toprol lasix glucophage synthroid nexium prilosec protonix zithromax augmentin
keflex cipro levaquin flagyl zoloft prozac lexapro celexa effexor cymbalta
xanax ativan klonopin ambien neurontin lyrica ultram percocet vicodin tylenol
advil motrin aleve plavix coumadin eliquis xarelto lovenox flomax proscar
viagra ventolin advair symbicort spiriva singulair allegra zyrtec claritin
benadryl sudafed mucinex robitussin pepto imodium zofran phenergan compazine
reglan docusate senna miralax lactulose sucralfate carafate misoprostol
omeprazole esomeprazole lansoprazole dexlansoprazole ranitidine cimetidine
sucralfate metoclopramide ondansetron promethazine prochlorperazine
dicyclomine hyoscyamine loperamide diphenoxylate mesalamine sulfasalazine
budesonide prednisolone hydrocortisone triamcinolone betamethasone
fluocinonide mupirocin ketoconazole fluconazole nystatin clotrimazole
acyclovir valacyclovir oseltamivir tamiflu penicillin ampicillin dicloxacillin
cefuroxime cefdinir cefpodoxime cefixime ceftazidime cefepime meropenem
imipenem ertapenem gentamicin tobramycin amikacin clindamycin erythromycin
clarithromycin tetracycline minocycline nitrofurantoin fosfomycin
trimethoprim linezolid daptomycin fluconazole voriconazole amphotericin""".split()

PROBLEMS = {
    "hypertension": ["hypertension", "high blood pressure", "htn"],
    "diabetes mellitus": ["diabetes mellitus", "diabetes", "dm", "type 2 diabetes",
                          "type ii diabetes", "t2dm", "type 1 diabetes"],
    "hyperlipidemia": ["hyperlipidemia", "hypercholesterolemia", "high cholesterol"],
    "coronary artery disease": ["coronary artery disease", "cad", "ischemic heart disease"],
    "heart failure": ["heart failure", "congestive heart failure", "chf"],
    "atrial fibrillation": ["atrial fibrillation", "afib", "a-fib"],
    "myocardial infarction": ["myocardial infarction", "heart attack", "mi"],
    "stroke": ["stroke", "cerebrovascular accident", "cva"],
    "asthma": ["asthma"],
    "copd": ["copd", "chronic obstructive pulmonary disease", "emphysema"],
    "pneumonia": ["pneumonia"],
    "anemia": ["anemia", "anaemia"],
    "chronic kidney disease": ["chronic kidney disease", "ckd", "renal failure",
                               "renal insufficiency", "kidney failure"],
    "hypothyroidism": ["hypothyroidism"],
    "hyperthyroidism": ["hyperthyroidism"],
    "depression": ["depression", "depressive disorder"],
    "anxiety": ["anxiety", "anxiety disorder"],
    "gerd": ["gerd", "gastroesophageal reflux", "acid reflux", "reflux disease"],
    "obesity": ["obesity", "obese"],
    "osteoarthritis": ["osteoarthritis", "degenerative joint disease"],
    "back pain": ["back pain", "low back pain", "lumbago"],
    "headache": ["headache", "migraine"],
    "seizure": ["seizure", "epilepsy", "seizure disorder"],
    "cancer": ["cancer", "carcinoma", "malignancy", "neoplasm"],
    "breast cancer": ["breast cancer", "breast carcinoma"],
    "prostate cancer": ["prostate cancer", "prostate carcinoma"],
    "colon cancer": ["colon cancer", "colorectal cancer"],
    "lung cancer": ["lung cancer", "lung carcinoma"],
    "benign prostatic hyperplasia": ["benign prostatic hyperplasia", "bph",
                                    "prostate enlargement"],
    "urinary tract infection": ["urinary tract infection", "uti"],
    "cellulitis": ["cellulitis"],
    "sepsis": ["sepsis", "septicemia"],
    "deep vein thrombosis": ["deep vein thrombosis", "dvt"],
    "pulmonary embolism": ["pulmonary embolism", "pe"],
    "gout": ["gout"],
    "rheumatoid arthritis": ["rheumatoid arthritis"],
    "osteoporosis": ["osteoporosis", "osteopenia"],
    "dementia": ["dementia", "alzheimer"],
    "parkinson disease": ["parkinson"],
    "multiple sclerosis": ["multiple sclerosis"],
    "hepatitis": ["hepatitis"],
    "cirrhosis": ["cirrhosis"],
    "pancreatitis": ["pancreatitis"],
    "cholecystitis": ["cholecystitis", "gallstones", "cholelithiasis"],
    "appendicitis": ["appendicitis"],
    "diverticulitis": ["diverticulitis", "diverticulosis"],
    "inflammatory bowel disease": ["crohn", "ulcerative colitis", "inflammatory bowel"],
    "irritable bowel syndrome": ["irritable bowel", "ibs"],
    "peptic ulcer": ["peptic ulcer", "gastric ulcer", "duodenal ulcer", "ulcer"],
    "hernia": ["hernia"],
    "fracture": ["fracture", "fractured"],
    "sprain": ["sprain", "strain"],
    "laceration": ["laceration"],
    "cellulitis ": ["cellulitis"],
    "abscess": ["abscess"],
    "sinusitis": ["sinusitis"],
    "bronchitis": ["bronchitis"],
    "rhinitis": ["rhinitis", "allergic rhinitis"],
    "dermatitis": ["dermatitis", "eczema", "psoriasis"],
    "insomnia": ["insomnia"],
    "sleep apnea": ["sleep apnea", "apnea"],
    "edema": ["edema", "oedema", "swelling"],
    "chest pain": ["chest pain", "chest discomfort"],
    "shortness of breath": ["shortness of breath", "dyspnea", "dyspnoea", "sob"],
    "fever": ["fever", "febrile"],
    "cough": ["cough"],
    "nausea": ["nausea", "vomiting", "emesis"],
    "diarrhea": ["diarrhea", "diarrhoea"],
    "constipation": ["constipation"],
    "abdominal pain": ["abdominal pain", "stomach pain"],
    "dizziness": ["dizziness", "vertigo", "lightheadedness"],
    "fatigue": ["fatigue", "tiredness"],
    "weight loss": ["weight loss"],
    "weight gain": ["weight gain"],
    "bleeding": ["bleeding", "hemorrhage", "haemorrhage"],
    "infection": ["infection"],
    "pain": ["pain"],
    "hypertensive urgency": ["hypertensive urgency", "hypertensive crisis"],
    "hyperglycemia": ["hyperglycemia", "hyperglycaemia"],
    "hypoglycemia": ["hypoglycemia", "hypoglycaemia"],
    "hyponatremia": ["hyponatremia"],
    "hyperkalemia": ["hyperkalemia"],
    "hypokalemia": ["hypokalemia"],
    "acidosis": ["acidosis"],
    "alkalosis": ["alkalosis"],
    "thrombocytopenia": ["thrombocytopenia"],
    "leukocytosis": ["leukocytosis"],
    "effusion": ["effusion", "pleural effusion"],
    "pneumothorax": ["pneumothorax"],
    "atelectasis": ["atelectasis"],
    "consolidation": ["consolidation"],
    "mass": ["mass", "tumor", "tumour", "lesion", "nodule"],
    "cyst": ["cyst"],
    "polyp": ["polyp"],
    "stenosis": ["stenosis"],
    "aneurysm": ["aneurysm"],
    "thrombosis": ["thrombosis", "thrombus", "clot"],
    "embolism": ["embolism"],
    "ischemia": ["ischemia", "ischaemia", "ischemic"],
    "necrosis": ["necrosis", "gangrene"],
    "ulceration": ["ulceration"],
    "inflammation": ["inflammation", "inflammatory"],
    "atrophy": ["atrophy"],
    "hypertrophy": ["hypertrophy"],
    "fibrosis": ["fibrosis"],
    "scoliosis": ["scoliosis"],
    "kyphosis": ["kyphosis"],
    "arthritis": ["arthritis"],
    "bursitis": ["bursitis"],
    "tendinitis": ["tendinitis", "tendonitis"],
    "carpal tunnel": ["carpal tunnel"],
    "neuropathy": ["neuropathy", "neuralgia"],
    "radiculopathy": ["radiculopathy"],
    "herniated disc": ["herniated disc", "disc herniation", "herniated disk"],
    "cataract": ["cataract"],
    "glaucoma": ["glaucoma"],
    "retinopathy": ["retinopathy"],
    "macular degeneration": ["macular degeneration"],
    "hearing loss": ["hearing loss"],
    "tinnitus": ["tinnitus"],
    "dysphagia": ["dysphagia"],
    "incontinence": ["incontinence"],
    "erectile dysfunction": ["erectile dysfunction"],
    "infertility": ["infertility"],
    "endometriosis": ["endometriosis"],
    "fibroids": ["fibroid", "fibroids", "leiomyoma"],
    "pregnancy": ["pregnancy", "pregnant"],
    "preeclampsia": ["preeclampsia", "pre-eclampsia"],
    "menopause": ["menopause", "menopausal"],
    "allergy": ["allergy", "allergies", "allergic"],
    "anaphylaxis": ["anaphylaxis"],
    "hiv": ["hiv", "aids"],
    "tuberculosis": ["tuberculosis"],
    "influenza": ["influenza", "flu"],
    "covid": ["covid", "coronavirus"],
    "lyme disease": ["lyme"],
    "shingles": ["shingles", "herpes zoster"],
    "herpes": ["herpes"],
    "warts": ["wart", "warts"],
    "acne": ["acne"],
    "alopecia": ["alopecia", "hair loss"],
    "vitiligo": ["vitiligo"],
    "melanoma": ["melanoma"],
    "basal cell carcinoma": ["basal cell"],
    "squamous cell carcinoma": ["squamous cell"],
    "lymphoma": ["lymphoma"],
    "leukemia": ["leukemia", "leukaemia"],
    "myeloma": ["myeloma"],
    "sarcoma": ["sarcoma"],
    "glioma": ["glioma", "glioblastoma"],
    "meningioma": ["meningioma"],
}
PROBLEMS = {k.strip(): v for k, v in PROBLEMS.items()}

NEG_PRE = ["no evidence of", "no sign of", "no signs of", "negative for",
           "denies", "denied", "without", "free of", "rules out", "rule out",
           "ruled out", "not", "no", "never", "absence of", "absent",
           "unremarkable for", "non"]
NEG_POST = ["ruled out", "unlikely", "negative", "absent", "resolved"]
PSEUDO = ["no change", "no increase", "no decrease", "not only", "no longer"]
CLAUSE_BREAKS = {"but", "however", "although", "though", "except", "yet"}


def rxnorm_lookup(names):
    out = {}
    for name in names:
        try:
            r = requests.get("https://rxnav.nlm.nih.gov/REST/rxcui.json",
                             params={"name": name}, timeout=20)
            ids = r.json().get("idGroup", {}).get("rxnormId", [])
            out[name] = ids[0] if ids else ""
        except Exception:
            out[name] = ""
    return out


def build_matcher(mapping):
    """mapping: canonical -> [surface forms]. Longest-first alternation."""
    forms = []
    for canon, surfaces in mapping.items():
        for s in surfaces:
            forms.append((s.lower(), canon))
    forms.sort(key=lambda x: -len(x[0]))
    pattern = re.compile(r"\b(" + "|".join(re.escape(f) for f, _ in forms) + r")\b",
                         re.I)
    lookup = dict(forms)
    return pattern, lookup


def is_negated(text_lower, start, end):
    window = text_lower[max(0, start - 90):start]
    tokens = re.findall(r"[a-z']+", window)
    # clause boundary: ignore triggers before a break word in the window
    for i, tok in enumerate(tokens):
        if tok in CLAUSE_BREAKS:
            tokens = tokens[i + 1:]
    tail = " ".join(tokens[-7:])
    if any(p in tail for p in PSEUDO):
        return False
    if any(re.search(r"\b" + re.escape(t) + r"\b", tail) for t in NEG_PRE):
        return True
    after = " ".join(re.findall(r"[a-z']+", text_lower[end:end + 40])[:4])
    return any(re.search(r"\b" + re.escape(t) + r"\b", after) for t in NEG_POST)


def extract_note(text, med_pat, med_lookup, prob_pat, prob_lookup):
    low = text.lower()
    meds = Counter(med_lookup[m.group(1).lower()] for m in med_pat.finditer(low))
    affirmed, negated = Counter(), Counter()
    examples = []
    for m in prob_pat.finditer(low):
        canon = prob_lookup[m.group(1).lower()]
        if is_negated(low, m.start(), m.end()):
            negated[canon] += 1
            if len(examples) < 3:
                examples.append(text[max(0, m.start() - 60):m.end() + 30].replace("\n", " "))
        else:
            affirmed[canon] += 1
    return meds, affirmed, negated, examples


def main():
    meds_unique = sorted(set(MEDICATIONS))
    rx = rxnorm_lookup(meds_unique)
    med_map = {m: [m] for m in meds_unique}
    pd.DataFrame([{"medication": m, "rxcui": rx[m]} for m in meds_unique]).to_csv(
        TABLES / "medication_dictionary.csv", index=False)
    prob_rows = [{"problem": c, "surface_forms": "; ".join(s)}
                 for c, s in sorted(PROBLEMS.items())]
    pd.DataFrame(prob_rows).to_csv(TABLES / "problem_dictionary.csv", index=False)

    med_pat, med_lookup = build_matcher(med_map)
    prob_pat, prob_lookup = build_matcher(PROBLEMS)

    df = pd.read_csv(RAW / "mtsamples.csv", low_memory=False)
    df = df[df["transcription"].notna()].reset_index(drop=True)
    med_total, aff_total, neg_total = Counter(), Counter(), Counter()
    by_spec = {}
    kw_stats = {"notes_with_keywords": 0, "notes_keyword_hit": 0,
                "keyword_terms_in_dict": 0, "keyword_terms_extracted": 0,
                "extracted_mentions": 0, "extracted_in_keywords": 0}
    neg_examples = []
    with gzip.open(HERE / "note_level.jsonl.gz", "wt") as fh:
        for i, row in df.iterrows():
            text = str(row["transcription"])
            meds, aff, neg, examples = extract_note(text, med_pat, med_lookup,
                                                    prob_pat, prob_lookup)
            med_total.update(meds); aff_total.update(aff); neg_total.update(neg)
            neg_examples += examples[:1]
            spec = str(row["medical_specialty"]).strip()
            s = by_spec.setdefault(spec, Counter())
            s["notes"] += 1
            s["med_mentions"] += sum(meds.values())
            s["problem_mentions"] += sum(aff.values()) + sum(neg.values())
            s["negated_mentions"] += sum(neg.values())
            fh.write(json.dumps({
                "note_id": int(i), "specialty": spec,
                "sample_name": str(row["sample_name"]),
                "medications": dict(meds),
                "problems_affirmed": dict(aff),
                "problems_negated": dict(neg)}) + "\n")
            # weak-label evaluation against keywords + sample_name
            kw = "" if pd.isna(row["keywords"]) else str(row["keywords"]).lower()
            label_text = kw + " " + str(row["sample_name"]).lower()
            if kw.strip():
                kw_stats["notes_with_keywords"] += 1
                terms = [t.strip() for t in kw.split(",") if t.strip()]
                dict_terms = [t for t in terms
                              if any(t == s_ or t in s_ or s_ in t
                                     for surfaces in PROBLEMS.values() for s_ in surfaces)]
                kw_stats["keyword_terms_in_dict"] += len(dict_terms)
                extracted_forms = set()
                for canon in list(aff) + list(neg):
                    extracted_forms.update(PROBLEMS[canon])
                kw_stats["keyword_terms_extracted"] += sum(
                    1 for t in dict_terms
                    if any(t == e or t in e or e in t for e in extracted_forms))
                hit = any(any(s_ in label_text for s_ in PROBLEMS[c])
                          for c in list(aff) + list(neg))
                kw_stats["notes_keyword_hit"] += int(hit)
            for canon, n in list(aff.items()) + list(neg.items()):
                kw_stats["extracted_mentions"] += n
                if any(s_ in label_text for s_ in PROBLEMS[canon]):
                    kw_stats["extracted_in_keywords"] += n

    def top_table(counter, name, col):
        t = pd.DataFrame(counter.most_common(25), columns=[col, "mentions"])
        t.to_csv(TABLES / name, index=False)
        return t

    top_meds = top_table(med_total, "top_medications.csv", "medication")
    top_probs = top_table(aff_total + neg_total, "top_problems.csv", "problem")
    neg_rows = []
    for canon in sorted(set(aff_total) | set(neg_total)):
        a, n = aff_total[canon], neg_total[canon]
        if a + n >= 30:
            neg_rows.append({"problem": canon, "affirmed": a, "negated": n,
                             "negated_pct": round(100 * n / (a + n), 1)})
    neg_df = pd.DataFrame(neg_rows).sort_values("negated_pct", ascending=False)
    neg_df.to_csv(TABLES / "negation_by_problem.csv", index=False)
    spec_df = pd.DataFrame([{"specialty": k, **v} for k, v in by_spec.items()])
    spec_df["meds_per_note"] = (spec_df["med_mentions"] / spec_df["notes"]).round(2)
    spec_df["problems_per_note"] = (spec_df["problem_mentions"] / spec_df["notes"]).round(2)
    spec_df["negated_pct"] = (100 * spec_df["negated_mentions"]
                              / spec_df["problem_mentions"].replace(0, pd.NA)).round(1)
    spec_df.sort_values("notes", ascending=False).to_csv(TABLES / "by_specialty.csv", index=False)

    weak = {
        "notes_with_keywords": kw_stats["notes_with_keywords"],
        "note_level_keyword_hit_pct": round(
            100 * kw_stats["notes_keyword_hit"] / max(1, kw_stats["notes_with_keywords"]), 1),
        "keyword_term_recall_pct": round(
            100 * kw_stats["keyword_terms_extracted"] / max(1, kw_stats["keyword_terms_in_dict"]), 1),
        "extracted_mention_keyword_support_pct": round(
            100 * kw_stats["extracted_in_keywords"] / max(1, kw_stats["extracted_mentions"]), 1),
        "caveat": "keywords/sample_name are weak labels (indexing terms, not "
                  "span annotations); these are agreement proxies, not gold-standard "
                  "precision/recall",
    }
    pd.DataFrame([weak]).to_csv(TABLES / "weak_label_eval.csv", index=False)
    results = {
        "notes": int(len(df)),
        "medication_dictionary_size": len(meds_unique),
        "rxnorm_validated": int(sum(1 for v in rx.values() if v)),
        "problem_dictionary_size": len(PROBLEMS),
        "medication_mentions": int(sum(med_total.values())),
        "problem_mentions_affirmed": int(sum(aff_total.values())),
        "problem_mentions_negated": int(sum(neg_total.values())),
        "negated_share_pct": round(100 * sum(neg_total.values())
                                   / max(1, sum(aff_total.values()) + sum(neg_total.values())), 1),
        "top_medication": top_meds.iloc[0].to_dict(),
        "top_problem": top_probs.iloc[0].to_dict(),
        "weak_label_eval": weak,
        "negation_examples": neg_examples[:6],
    }
    (HERE / "extract_results.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps(results, indent=1, default=str)[:2200])
    print(top_meds.head(8).to_string(index=False))
    print(neg_df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
