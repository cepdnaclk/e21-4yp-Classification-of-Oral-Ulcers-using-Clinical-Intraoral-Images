"""PROVISIONAL patient-level split for the demo run (Member 2).

Why provisional: the official split is Member 1's job (their demo Step 6). This one
uses the same rules so we can start now; replace it with Member 1's split when it
exists, and re-run everything after it.

Rules
  * Unit of splitting = PATIENT. Every image of a patient lands in one set.
  * Stratify by each patient's MOST SEVERE category (OCA > OPMD > Benign > Healthy),
    because 193 patients have images in more than one category.
  * 70 / 15 / 15 of patients, seed 42. Written once; refuses to overwrite.
Prints counts only (no IDs).
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from oralcls.data import manifest_path, split_path
from oralseg.paths import load_paths

SEVERITY = {"Healthy": 0, "Benign": 1, "OPMD": 2, "OCA": 3}
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing split (avoid!)")
    args = ap.parse_args()

    P = load_paths()
    out = split_path(P)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists. A split is frozen once made; use --force only if you are sure.")

    m = pd.read_csv(manifest_path(P), dtype=str)
    m = m[m["include"].str.lower() == "true"]
    sev = m["source_category"].map(SEVERITY)
    assert sev.notna().all()
    pat = (m.assign(sev=sev).groupby("patient_id")["sev"].max()).rename("stratum").reset_index()

    train_val, test = train_test_split(pat, test_size=0.15, stratify=pat["stratum"], random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85, stratify=train_val["stratum"],
                                  random_state=SEED)
    which = {**{p: "train" for p in train.patient_id}, **{p: "val" for p in val.patient_id},
             **{p: "test" for p in test.patient_id}}

    s = m[["image_id", "patient_id", "source_category"]].copy()
    s["split"] = s["patient_id"].map(which)
    assert s["split"].notna().all()
    assert (s.groupby("patient_id")["split"].nunique() == 1).all(), "LEAKAGE"

    out.parent.mkdir(parents=True, exist_ok=True)
    s[["image_id", "patient_id", "split"]].to_csv(out, index=False)

    print(f"wrote {out}")
    print("patients per split:", s.groupby("split")["patient_id"].nunique().to_dict())
    print("\nimages per split x category:")
    print(pd.crosstab(s["split"], s["source_category"], margins=True).to_string())
    print("\npatients per split x most-severe category:")
    ps = pat.assign(split=pat.patient_id.map(which))
    inv = {v: k for k, v in SEVERITY.items()}
    print(pd.crosstab(ps["split"], ps["stratum"].map(inv), margins=True).to_string())


if __name__ == "__main__":
    main()
