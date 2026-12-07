"""Patient-level train/val/test split (CLAUDE.md §5 Leakage) — dataset-independent.

Intuition: a patient's photos look alike (same mouth, same lesion, same phone), so if
one patient sits in both train and test the test score measures memory, not skill.
We therefore split PATIENTS, and stratify on one label per patient so rare classes
are spread evenly across the splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

N_FOLDS = 20  # 1 fold = 5% of patients; test = 3 folds, val = 3 folds, train = 14


def patient_label(df: pd.DataFrame, label_col: str, severity: list[str],
                  group_col: str = "patient_id") -> pd.Series:
    """One label per patient: the most severe label among their images.

    `severity` lists labels from most to least severe. Used ONLY to stratify the
    split; each image keeps its own label everywhere else.
    """
    unknown = set(df[label_col]) - set(severity)
    assert not unknown, f"labels missing from severity order: {sorted(unknown)}"
    rank = df[label_col].map({lab: i for i, lab in enumerate(severity)})
    best = rank.groupby(df[group_col]).min()
    return best.map(dict(enumerate(severity))).rename("patient_label")


def make_split(labels: pd.Series, seed: int, test_folds: int = 3, val_folds: int = 3) -> pd.Series:
    """labels: index = patient_id, value = stratification label. Returns patient -> split."""
    pids = labels.index.to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=pids)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(pids)), labels.to_numpy(), groups=pids)):
        fold.iloc[idx] = k
    assert (fold >= 0).all()
    split = pd.Series("train", index=pids, name="split")
    split[fold < test_folds] = "test"
    split[(fold >= test_folds) & (fold < test_folds + val_folds)] = "val"
    return split


def assert_no_leakage(df: pd.DataFrame, group_col: str = "patient_id") -> None:
    """Every image has a split, and every patient appears in exactly one split."""
    assert df["split"].isin(["train", "val", "test"]).all(), "image without a valid split"
    n = df.groupby(group_col)["split"].nunique()
    assert (n == 1).all(), f"patients in >1 split: {n[n > 1].index.tolist()[:5]}"
    sets = {s: set(df.loc[df["split"] == s, group_col]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
