"""Step 6: patient-level train/val/test split (70/15/15 of patients), frozen once written.

Reads:  <derived_root>/manifest/manifest_v0.csv
Writes: <derived_root>/splits/split_v0.csv   image_id, patient_id, patient_label, include, split
Run:    .venv/bin/python scripts/make_split.py            (refuses to overwrite an existing split)

Decisions (CLAUDE.md §10 item 11, decided 2026-12-08, before any training):
  stratify on the patient's MOST SEVERE category: OCA > OPMD > Benign > Healthy.
  Excluded images keep their patient's split, so a patient never appears in two splits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.manifest import validate  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402
from oralseg.split import assert_no_leakage, make_split, patient_label  # noqa: E402

SEED = 42
SEVERITY = ["OCA", "OPMD", "Benign", "Healthy"]
ORDER = ["train", "val", "test"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite a frozen split (only before anyone uses it)")
    args = ap.parse_args()

    P = load_paths()
    out = P.derived_root / "splits" / "split_v0.csv"
    if out.exists() and not args.force:
        sys.exit(f"{out} exists and is frozen. Use --force only if nobody has trained on it yet.")

    man = pd.read_csv(P.derived_root / "manifest" / "manifest_v0.csv", dtype={"image_id": str}, keep_default_na=False)
    lab = patient_label(man, "source_category", SEVERITY)
    split = make_split(lab, seed=SEED)

    man["patient_label"] = man["patient_id"].map(lab)
    man["split"] = man["patient_id"].map(split)
    assert_no_leakage(man)
    validate(man)  # schema check incl. its own patient-in-one-split check

    out.parent.mkdir(parents=True, exist_ok=True)
    man[["image_id", "patient_id", "patient_label", "include", "split"]].to_csv(out, index=False)

    inc = man[man["include"].astype(str) == "True"]
    multi = (man.groupby("patient_id")["source_category"].nunique() > 1).sum()
    print(f"seed={SEED}  patients={len(lab)}  multi-category patients={multi}")
    print("\nPATIENTS by stratification label (row %):")
    t = pd.crosstab(split, lab).reindex(ORDER)[SEVERITY]
    print(t.assign(total=t.sum(axis=1), pct=(100 * t.sum(axis=1) / t.values.sum()).round(1)))
    print("\nINCLUDED IMAGES by own category:")
    t = pd.crosstab(inc["split"], inc["source_category"]).reindex(ORDER)[SEVERITY]
    print(t.assign(total=t.sum(axis=1), pct=(100 * t.sum(axis=1) / t.values.sum()).round(1)))
    print("\nINCLUDED IMAGES with a lesion vs empty mask:")
    print(pd.crosstab(inc["split"], inc["source_category"] != "Healthy").reindex(ORDER)
          .rename(columns={True: "lesion", False: "empty"}))
    print("\nEXCLUDED images:", man.loc[man["include"].astype(str) != "True", ["image_id", "split"]]
          .to_dict("records"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
