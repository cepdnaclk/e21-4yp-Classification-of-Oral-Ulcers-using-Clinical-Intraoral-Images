"""Paths config: annotations may be absent, but steps that need them must fail clearly."""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.paths import load_paths  # noqa: E402


def _config(tmp_path, annotations):
    (tmp_path / "images").mkdir()
    for n in ("images.csv", "patients.csv"):
        (tmp_path / n).write_text("x\n")
    cfg = {
        "dataset": "d",
        "raw": {
            "images_dir": str(tmp_path / "images"),
            "annotations_json": annotations,
            "imagewise_csv": str(tmp_path / "images.csv"),
            "patientwise_csv": str(tmp_path / "patients.csv"),
        },
        "derived_root": str(tmp_path / "derived"),
    }
    f = tmp_path / "paths.yaml"
    f.write_text(yaml.safe_dump(cfg))
    return f


def test_unset_annotations(tmp_path):
    P = load_paths(_config(tmp_path, None))
    assert P.annotations_json is None
    P.check(need_annotations=False)
    with pytest.raises(FileNotFoundError, match="needs annotations"):
        P.check()


def test_set_but_missing_annotations_always_fail(tmp_path):
    P = load_paths(_config(tmp_path, str(tmp_path / "gone.json")))
    with pytest.raises(FileNotFoundError, match="gone.json"):
        P.check(need_annotations=False)
