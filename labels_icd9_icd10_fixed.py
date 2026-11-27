"""Build cardiac labels (HF, AF, IHD) from MIMIC-IV ICD-9/ICD-10 diagnosis codes."""
import os

import pandas as pd

from config import DATA_ROOT, MIMIC_HOSP_DIR

DATA = os.path.join(DATA_ROOT, "symile_mimic_data.csv")
DIAG = os.path.join(MIMIC_HOSP_DIR, "diagnoses_icd.csv.gz")

df = pd.read_csv(DATA)

diag = pd.read_csv(
    DIAG,
    compression="gzip",
    usecols=["hadm_id", "icd_code", "icd_version"]
)

diag = diag[diag["hadm_id"].isin(df["hadm_id"])].copy()

print(f"Diagnostics après alignement : {len(diag)}")

targets = {
    "HF": {
        9:  ["428"],
        10: ["I50"],
    },
    "AF": {

        9:  ["4273"],
        10: ["I48"],
    },
    "IHD": {
        9:  ["410", "411", "412", "413", "414"],
        10: ["I20", "I21", "I22", "I23", "I24", "I25"],
    },
}

diag["code_clean"] = diag["icd_code"].astype(str).str.replace(".", "", regex=False).str.upper()

labels = pd.DataFrame({"hadm_id": df["hadm_id"].unique()})

for disease, versions in targets.items():
    mask = pd.Series(False, index=diag.index)
    for version, prefixes in versions.items():
        version_mask = diag["icd_version"] == version
        prefix_mask = diag["code_clean"].str.startswith(tuple(prefixes))
        mask |= (version_mask & prefix_mask)

    positive_hadm = set(diag.loc[mask, "hadm_id"])
    labels[disease] = labels["hadm_id"].isin(positive_hadm)

df = df.merge(labels, on="hadm_id", how="left")

for disease in targets:
    df[disease] = df[disease].fillna(False).astype(bool)

print("=" * 70)
print("LABELS CARDIAQUES")
print("=" * 70)

for disease in ["HF", "AF", "IHD"]:
    n = df[disease].sum()
    print(f"{disease:5s}: {n:5d} admissions ({100*n/len(df):5.2f}%)")

labels.to_csv(os.path.join(DATA_ROOT, "labels.csv"), index=False)
print("\nCSV sauvegardé : labels.csv (hadm_id, HF, AF, IHD)")
