"""Manifest schema (CLAUDE.md §7) and validation — dataset-independent.

Each dataset has its own small adapter script that maps its raw fields onto
SCHEMA_COLUMNS; everything downstream reads only the manifest, so it runs
unchanged on the demo data and on the real ulcer data.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SCHEMA_COLUMNS = [
    "image_id", "patient_id", "visit_id", "orig_path",
    "level1_label", "level2_label", "label_source",
    "width", "height", "device", "capture_date",
    "quality_flag", "duplicate_group", "annotation_status",
    "include", "exclude_reason", "split",
]

ALLOWED = {
    # NA allowed where the source does not provide the field.
    "level1_label": {"normal", "ulcer", "non_ulcer_lesion", "NA"},
    "level2_label": {"malignant", "traumatic", "skin_associated", "NA"},
    "label_source": {"histopathology", "clinical", "not_reported"},
    "quality_flag": {"ok", "blur", "dark", "bright", "low_res", "glare", "partial", "unchecked"},
    # "external" = annotations made outside our project (e.g. the demo dataset authors)
    "annotation_status": {"none", "draft", "reviewed", "approved", "rejected", "external"},
    "split": {"train", "val", "test", ""},
}


def validate(df: pd.DataFrame, images_dir: Path | None = None) -> None:
    """Raise AssertionError on any schema violation. Silent on success."""
    missing = [c for c in SCHEMA_COLUMNS if c not in df.columns]
    assert not missing, f"missing schema columns: {missing}"

    assert df["image_id"].notna().all() and df["image_id"].is_unique, "image_id must be unique and non-null"
    assert df["patient_id"].notna().all() and (df["patient_id"] != "").all(), "patient_id must be non-empty"
    assert df["orig_path"].is_unique, "orig_path must be unique"

    for col, allowed in ALLOWED.items():
        bad = set(df[col].fillna("").astype(str)) - allowed
        assert not bad, f"{col}: values not allowed {sorted(bad)}"

    assert (df["width"].astype(int) > 0).all() and (df["height"].astype(int) > 0).all(), "width/height must be > 0"

    inc = df["include"].astype(str).str.lower().map({"true": True, "false": False})
    assert inc.notna().all(), "include must be True/False"
    reason = df["exclude_reason"].fillna("").astype(str)
    assert ((~inc) == (reason != "")).all(), "exclude_reason must be set iff include is False"

    # A patient's images must never be split across train/val/test.
    s = df[df["split"].fillna("") != ""]
    if len(s):
        per_patient = s.groupby("patient_id")["split"].nunique()
        assert (per_patient == 1).all(), f"patients in >1 split: {per_patient[per_patient > 1].index.tolist()[:5]}"

    if images_dir is not None:
        absent = [p for p in df["orig_path"] if not (Path(images_dir) / p).exists()]
        assert not absent, f"{len(absent)} orig_path files not found, e.g. {absent[:3]}"


def is_normal(df: pd.DataFrame) -> pd.Series:
    """Normal (healthy) images = empty lesion mask by definition. Same rule for every dataset."""
    return df["level1_label"].astype(str) == "normal"
