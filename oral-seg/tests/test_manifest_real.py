import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_manifest_real import check_files, map_quality, to_manifest  # noqa: E402
from oralseg.manifest import validate  # noqa: E402
from oralseg.paths import load_dataset_cfg  # noqa: E402


def release() -> pd.DataFrame:
    base = dict(batch="SL 20", width="100", height="80", diagnosis="traumatic ulcer", histopath_diagnosis="",
                image_category="", quality_flags="", metadata_inherited="False")
    return pd.DataFrame([
        {**base, "image_id": "00123456", "patient_id": "P1"},
        {**base, "image_id": "12e45678", "patient_id": "P1", "quality_flags": "blur+dark"},
        {**base, "image_id": "abcdef01", "patient_id": "P2", "quality_flags": "low_res"},
    ])


def test_unlabelled_unannotated_images_are_held_back():
    m = to_manifest(release())
    validate(m)
    assert not m["include"].any()
    assert set(m["exclude_reason"]) == {"awaiting_annotation"}
    assert set(m["level1_label"]) == {"NA"}, "free-text diagnosis must not become a label"


def test_number_like_ids_survive_csv(tmp_path):
    to_manifest(release()).to_csv(tmp_path / "m.csv", index=False)
    back = pd.read_csv(tmp_path / "m.csv", dtype={"image_id": str}, keep_default_na=False)
    assert set(back["image_id"]) == {"00123456", "12e45678", "abcdef01"}
    validate(back)


def test_quality_mapping():
    assert [map_quality(q) for q in ("", "blur+dark", "bright+low_res")] == ["ok", "blur", "bright"]
    with pytest.raises(AssertionError, match="unknown quality"):
        map_quality("glitter")


def test_split_is_blocked_until_labels_are_decided():
    with pytest.raises(AssertionError, match="split_severity"):
        load_dataset_cfg("real_ulcer_v1")


def test_file_check_catches_missing_and_wrong_size(tmp_path):
    m = to_manifest(release())
    for p in m["orig_path"][:2]:
        Image.new("RGB", (100, 80)).save(tmp_path / p)
    with pytest.raises(AssertionError, match="files and images.csv differ"):
        check_files(m, tmp_path, None)
    last = tmp_path / m["orig_path"].iloc[2]
    Image.new("RGB", (100, 80)).save(last)
    assert check_files(m, tmp_path, None) == 3
    Image.new("RGB", (80, 100)).save(last)
    with pytest.raises(AssertionError, match="differ from images.csv in size"):
        check_files(m, tmp_path, None)
