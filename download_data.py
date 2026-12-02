"""Download the MTSamples medical-transcription corpus (CC0).

Primary source: Kaggle public API for tboyle10/medicaltranscriptions.
Fallback: the CC0 GitHub mirror used by the medkit project
(aneuraz/mtsamplesFR, data/mtsamples.csv).
Writes data/raw/mtsamples.csv and a provenance record data/raw/SOURCE.json.
"""
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/tboyle10/medicaltranscriptions"
MIRROR_URL = "https://raw.githubusercontent.com/aneuraz/mtsamplesFR/master/data/mtsamples.csv"


def from_kaggle():
    r = requests.get(KAGGLE_URL, timeout=180)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if not names:
            raise RuntimeError(f"no CSV in Kaggle zip: {z.namelist()}")
        return z.read(names[0]), f"Kaggle API zip member {names[0]}"


def from_mirror():
    r = requests.get(MIRROR_URL, timeout=180)
    r.raise_for_status()
    return r.content, "GitHub mirror aneuraz/mtsamplesFR data/mtsamples.csv"


def main():
    try:
        content, how = from_kaggle()
        source = KAGGLE_URL
    except Exception as exc:  # documented fallback, not silent
        print(f"Kaggle download failed ({exc}); using CC0 GitHub mirror")
        content, how = from_mirror()
        source = MIRROR_URL
    out = RAW / "mtsamples.csv"
    out.write_bytes(content)
    df = pd.read_csv(out, low_memory=False)
    record = {
        "dataset": "MTSamples medical transcriptions (mtsamples.com samples, "
                   "Kaggle tboyle10/medicaltranscriptions)",
        "license": "CC0 (public domain, per Kaggle listing)",
        "downloaded_from": source,
        "download_method": how,
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "bytes": len(content),
    }
    (RAW / "SOURCE.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
