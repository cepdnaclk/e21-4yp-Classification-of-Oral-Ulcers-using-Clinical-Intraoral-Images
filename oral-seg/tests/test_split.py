import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.split import assert_no_leakage, make_split, patient_label  # noqa: E402

SEV = ["OCA", "OPMD", "Benign", "Healthy"]


def test_patient_label_takes_most_severe():
    df = pd.DataFrame({"patient_id": ["a", "a", "b", "c", "c"],
                       "cat": ["Healthy", "OPMD", "Benign", "Benign", "OCA"]})
    lab = patient_label(df, "cat", SEV)
    assert lab.to_dict() == {"a": "OPMD", "b": "Benign", "c": "OCA"}


def test_patient_label_rejects_unknown_label():
    df = pd.DataFrame({"patient_id": ["a"], "cat": ["Ulcer"]})
    with pytest.raises(AssertionError, match="severity"):
        patient_label(df, "cat", SEV)


def _labels(n=400):
    cats = (["OCA"] * 40 + ["OPMD"] * 160 + ["Benign"] * 100 + ["Healthy"] * 100)[:n]
    return pd.Series(cats, index=[f"p{i}" for i in range(n)])


def test_split_proportions_and_stratification():
    lab = _labels()
    s = make_split(lab, seed=0)
    frac = s.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.03 and abs(frac["test"] - 0.15) < 0.03
    # rare class reaches every split
    for part in ("train", "val", "test"):
        assert (lab[s == part] == "OCA").sum() >= 4


def test_split_is_deterministic():
    lab = _labels()
    assert make_split(lab, seed=42).equals(make_split(lab, seed=42))


def test_leakage_assertion_catches_shared_patient():
    df = pd.DataFrame({"patient_id": ["a", "a", "b"], "split": ["train", "test", "val"]})
    with pytest.raises(AssertionError, match="more than|>1"):
        assert_no_leakage(df)
    df.loc[1, "split"] = "train"
    assert_no_leakage(df)
