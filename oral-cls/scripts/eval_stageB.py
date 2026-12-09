"""Stage B evaluation: combine fine-tuned Level 1 + Level 2 (routing) and compare to flat.

Reads preds_val_all.csv of the three runs (l1, l2, flat) for one model and seed.
Reports the same things as Stage A, plus a "sensitive routing" variant:
  Level 1 sends a case to Level 2 whenever P(suspicious) >= t, with t chosen so
  that at least TARGET of truly suspicious validation images are routed.
  Because t is chosen on validation and also scored there, that number is
  optimistic; the final test evaluation will be fair.

Usage: python scripts/eval_stageB.py --model resnet50 --seed 0
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from oralcls.data import FLAT_CLASSES, L1_CLASSES, L2_CLASSES
from oralcls.encoders import ENCODERS
from oralcls.metrics import bootstrap_ci, print_report, report, route, shortcut_check
from oralseg.paths import load_paths

TARGET = 0.90


def load(runs, task, model, seed, size, classes):
    f = runs / f"{task}_{model}_aug1_w1_s{seed}_{size}" / "preds_val_all.csv"
    if not f.exists():                                            # runs made before the naming change
        f = runs / f"{task}_{model}_s{seed}_{size}" / "preds_val_all.csv"
    assert f.exists(), f"missing {f}; train that run first"
    d = pd.read_csv(f, dtype={"image_id": str}).set_index("image_id")
    return d, d[[f"p_{c}" for c in classes]].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ENCODERS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args()
    P = load_paths()
    runs = P.derived_root / "cls" / "runs"

    d1, p1 = load(runs, "l1", a.model, a.seed, a.size, L1_CLASSES)
    d2, p2 = load(runs, "l2", a.model, a.seed, a.size, L2_CLASSES)
    df, pf = load(runs, "flat", a.model, a.seed, a.size, FLAT_CLASSES)
    assert (d1.index == d2.index).all() and (d1.index == df.index).all()

    e = d1[["patient_id", "device", "flat", "l1", "l2"]].reset_index()
    e["l1_pred"] = np.array(L1_CLASSES)[p1.argmax(1)]
    e["l2_pred"] = np.array(L2_CLASSES)[p2.argmax(1)]
    e["final_pred"] = route(e.l1_pred.to_numpy(), e.l2_pred.to_numpy())
    e["flat_pred"] = np.array(FLAT_CLASSES)[pf.argmax(1)]

    # sensitive routing threshold on P(suspicious)
    ps = p1[:, L1_CLASSES.index("suspicious")]
    true_s = (e.l1 == "suspicious").to_numpy()
    t = float(np.quantile(ps[true_s], 1 - TARGET))
    other = np.array(["healthy", "benign"])[p1[:, :2].argmax(1)]
    e["l1_sens"] = np.where(ps >= t, "suspicious", other)
    e["final_sens"] = route(e.l1_sens.to_numpy(), e.l2_pred.to_numpy())

    print(f"model={a.model} seed={a.seed} size={a.size}  val images={len(e)} patients={e.patient_id.nunique()}")
    res = {"model": a.model, "seed": a.seed, "size": a.size, "eval_split": "val"}

    r1 = report(e.l1, e.l1_pred, L1_CLASSES)
    res["level1"] = r1 | {"ci": bootstrap_ci(e, "l1", "l1_pred", L1_CLASSES)}
    print_report("Level 1 (fine-tuned)", r1, res["level1"]["ci"])

    sus = e[e.l1 == "suspicious"]
    res["level2_conditional"] = report(sus.l2, sus.l2_pred, L2_CLASSES)
    print_report("Level 2 CONDITIONAL (all true suspicious)", res["level2_conditional"])

    for key, col, title in [("two_level_end_to_end", "final_pred", "Two-level END-TO-END (argmax routing)"),
                            ("two_level_sensitive", "final_sens",
                             f"Two-level END-TO-END (sensitive routing, t={t:.3f}; optimistic)"),
                            ("flat", "flat_pred", "Flat 4-class (fine-tuned)")]:
        r = report(e.flat, e[col], FLAT_CLASSES)
        res[key] = r | {"ci": bootstrap_ci(e, "flat", col, FLAT_CLASSES),
                        "oca_recall_ci": bootstrap_ci(e, "flat", col, FLAT_CLASSES, metric="recall:oca")}
        print_report(title, r, res[key]["ci"])

    for name, col in [("argmax", "l1_pred"), ("sensitive", "l1_sens")]:
        lost = int((true_s & (e[col] != "suspicious")).sum())
        print(f"Routing loss ({name}): {lost} of {int(true_s.sum())} truly suspicious images")
    n_oca = res["flat"]["per_class"]["oca"]["n"]
    print("OCA recall (n=%d): two-level %.3f | sensitive %.3f | flat %.3f" % (
        n_oca, res["two_level_end_to_end"]["per_class"]["oca"]["recall"],
        res["two_level_sensitive"]["per_class"]["oca"]["recall"], res["flat"]["per_class"]["oca"]["recall"]))

    res["shortcut"] = shortcut_check(e)
    out = P.derived_root / "cls" / "results" / f"stageB_{a.model}_s{a.seed}_{a.size}_val.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
