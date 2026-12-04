"""Evaluation helpers: per-class report, two-level routing, patient bootstrap.

Key ideas in plain words
* Per-class recall: of all images that truly are class X, how many did we catch?
  This exposes weak rare classes that accuracy hides.
* Macro F1: the average F1 over classes, every class counting equally.
* Routing: Level 2 only sees what Level 1 called "suspicious". A suspicious case
  that Level 1 wrongly calls healthy/benign is lost, and counts as an error.
* Patient bootstrap: re-sample PATIENTS (not images) many times and recompute the
  metric, to get a 95% confidence interval. Images of one patient are correlated,
  so resampling images would make the interval look falsely narrow.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def report(y_true, y_pred, classes: list[str]) -> dict:
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    per = {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
               "f1": round(float(f[i]), 4), "n": int(n[i])} for i, c in enumerate(classes)}
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=classes, average="macro",
                                         zero_division=0)), 4),
        "per_class": per,
        "confusion": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "classes": classes,
    }


def route(l1_pred: np.ndarray, l2_pred: np.ndarray) -> np.ndarray:
    """Final 4-class prediction of the two-level system."""
    return np.where(l1_pred == "suspicious", l2_pred, l1_pred)


def bootstrap_ci(df: pd.DataFrame, true_col: str, pred_col: str, classes: list[str],
                 metric: str = "macro_f1", n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of macro F1 (or recall of one class: metric='recall:<class>'), resampling patients."""
    rng = np.random.default_rng(seed)
    groups = {p: g.index.to_numpy() for p, g in df.groupby("patient_id")}
    pats = np.array(list(groups))
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[p] for p in rng.choice(pats, size=len(pats), replace=True)])
        sub = df.loc[idx]
        if metric == "macro_f1":
            present = [c for c in classes if (sub[true_col] == c).any()]   # skip classes absent in this resample
            v = f1_score(sub[true_col], sub[pred_col], labels=present, average="macro", zero_division=0)
        else:
            c = metric.split(":", 1)[1]
            t = sub[true_col] == c
            if t.sum() == 0:
                continue
            v = float((sub.loc[t, pred_col] == c).mean())
        vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def print_report(title: str, rep: dict, ci: tuple | None = None) -> None:
    extra = f"  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
    print(f"\n== {title}: macro F1 {rep['macro_f1']:.3f}{extra}")
    for c, d in rep["per_class"].items():
        print(f"   {c:<11} recall {d['recall']:.3f}  precision {d['precision']:.3f}  "
              f"f1 {d['f1']:.3f}  n={d['n']}")
    cl = rep["classes"]
    print("   confusion (rows=true, cols=pred):", " ".join(f"{c[:6]:>7}" for c in cl))
    for c, row in zip(cl, rep["confusion"]):
        print(f"   {c[:10]:<31}" + " ".join(f"{v:>7}" for v in row))
