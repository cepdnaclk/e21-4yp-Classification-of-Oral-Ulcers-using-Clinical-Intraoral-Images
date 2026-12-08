import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.manifest import SCHEMA_COLUMNS, validate  # noqa: E402


def good() -> pd.DataFrame:
    base = dict(visit_id="NA", level1_label="normal", level2_label="NA", label_source="clinical",
                width=100, height=80, device="NA", capture_date="NA", quality_flag="ok",
                duplicate_group="NA", annotation_status="approved", include=True, exclude_reason="", split="")
    return pd.DataFrame([
        {**base, "image_id": "A-1-1", "patient_id": "A-1", "orig_path": "A-1-1.jpg"},
        {**base, "image_id": "A-1-2", "patient_id": "A-1", "orig_path": "A-1-2.jpg"},
        {**base, "image_id": "B-2-1", "patient_id": "B-2", "orig_path": "B-2-1.jpg"},
    ])[SCHEMA_COLUMNS]


def test_valid_manifest_passes():
    validate(good())


def test_duplicate_image_id_fails():
    df = good()
    df.loc[1, "image_id"] = "A-1-1"
    with pytest.raises(AssertionError, match="image_id"):
        validate(df)


def test_bad_label_fails():
    df = good()
    df.loc[0, "level1_label"] = "OPMD"
    with pytest.raises(AssertionError, match="level1_label"):
        validate(df)


def test_exclude_reason_required():
    df = good()
    df.loc[0, "include"] = False
    with pytest.raises(AssertionError, match="exclude_reason"):
        validate(df)


def test_patient_in_two_splits_fails():
    df = good()
    df["split"] = ["train", "test", "val"]  # patient A-1 in train AND test
    with pytest.raises(AssertionError, match="patients in >1 split"):
        validate(df)


def test_is_normal_uses_level1_label():
    from oralseg.manifest import is_normal
    df = pd.DataFrame({"level1_label": ["normal", "NA", "ulcer", "non_ulcer_lesion"]})
    assert is_normal(df).tolist() == [True, False, False, False]


def test_dataset_cfg_loads_demo_and_rejects_unknown(tmp_path):
    from oralseg.paths import load_dataset_cfg
    d = load_dataset_cfg("demo_piyarathne2024")
    assert d["split_severity"][0] == "OCA" and d["category_col"] == "source_category"
    with pytest.raises(KeyError, match="no block"):
        load_dataset_cfg("not_a_dataset")
    (tmp_path / "d.yaml").write_text("x:\n  split_severity: [a, b]\n")
    assert load_dataset_cfg("x", tmp_path / "d.yaml")["category_col"] == "level1_label"  # default
