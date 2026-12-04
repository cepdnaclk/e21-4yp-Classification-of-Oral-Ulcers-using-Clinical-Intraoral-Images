"""Stage A, step 2: train small heads on FROZEN features and evaluate.

Heads (logistic regression, class-weighted so rare classes are not ignored):
  Level 1  healthy / benign / suspicious   trained on all training images
  Level 2  opmd / oca                      trained on TRUE suspicious training images
  Flat     healthy / benign / opmd / oca   comparison model
The regularisation strength C is chosen on the VALIDATION set (macro F1).

Evaluation (on --eval val by default):
  * Level 1 report
  * Level 2 CONDITIONAL: on all truly suspicious images
  * Level 2 ROUTED / end-to-end: final 4-class output of Level 1 -> Level 2
  * Flat 4-class model, for comparison with the two-level system
  * Patient-bootstrap 95% CIs, OCA recall
  * Shortcut check: healthy-recall by filename prefix and by camera device

Use --eval test ONLY ONCE, after every choice (models, sizes, C grid) is frozen.

Usage:  python scripts/eval_frozen.py --model resnet50
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from oralcls.data import FLAT_CLASSES, L1_CLASSES, L2_CLASSES, load_table
from oralcls.encoders import ENCODERS
from oralcls.metrics import bootstrap_ci, print_report, report, route
from oralseg.paths import load_paths

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SEED = 42


def fit_head(Xtr, ytr, Xva, yva, classes):
    """Choose C on validation macro F1, return the fitted model and chosen C."""
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(Xtr, ytr)
        f = f1_score(yva, clf.predict(Xva), labels=classes, average="macro", zero_division=0)
        if best is None or f > best[0]:
            best = (f, C, clf)
    return best[2], best[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ENCODERS))
    ap.add_argument("--eval", default="val", choices=["val", "test"])
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()
    if args.eval == "test":
        print("!! Evaluating on TEST. Do this once, after all choices are frozen. !!")

    P = load_paths()
    feat_dir = P.derived_root / "cls" / "features"
    hits = sorted(feat_dir.glob(f"enc-v1-frozen-{ENCODERS[args.model].replace('.', '-')}-{args.size}-*.npz"))
    assert hits, f"no features for {args.model}; run extract_features.py first"
    z = np.load(hits[-1], allow_pickle=True)
    version = hits[-1].stem

    table = load_table(P).set_index("image_id")
    ids = z["image_ids"].astype(str)
    assert set(ids) == set(table.index), "features do not match the current manifest/split; re-extract"
    t = table.loc[ids].reset_index()
    X = z["features"]

    tr, va = (t["split"] == "train").to_numpy(), (t["split"] == "val").to_numpy()
    ev = (t["split"] == args.eval).to_numpy()
    scaler = StandardScaler().fit(X[tr])          # fitted on TRAINING data only
    Xs = scaler.transform(X)

    # Level 1
    l1, c1 = fit_head(Xs[tr], t.l1[tr], Xs[va], t.l1[va], L1_CLASSES)
    # Level 2: trained on TRUE suspicious only
    s_tr, s_va = tr & (t.l1 == "suspicious").to_numpy(), va & (t.l1 == "suspicious").to_numpy()
    l2, c2 = fit_head(Xs[s_tr], t.l2[s_tr], Xs[s_va], t.l2[s_va], L2_CLASSES)
    # Flat comparison
    fl, cf = fit_head(Xs[tr], t.flat[tr], Xs[va], t.flat[va], FLAT_CLASSES)

    e = t[ev].copy().reset_index(drop=True)
    Xe = Xs[ev]
    e["l1_pred"] = l1.predict(Xe)
    e["l2_pred"] = l2.predict(Xe)                 # used for routing and conditional eval
    e["final_pred"] = route(e["l1_pred"].to_numpy(), e["l2_pred"].to_numpy())
    e["flat_pred"] = fl.predict(Xe)

    print(f"model={args.model}  encoder={version}  eval={args.eval}  "
          f"images={len(e)} patients={e.patient_id.nunique()}  C: L1={c1} L2={c2} flat={cf}")

    res = {"model": args.model, "encoder_version": version, "eval_split": args.eval,
           "C": {"l1": c1, "l2": c2, "flat": cf}}

    r1 = report(e.l1, e.l1_pred, L1_CLASSES)
    res["level1"] = r1 | {"ci": bootstrap_ci(e, "l1", "l1_pred", L1_CLASSES)}
    print_report("Level 1 (healthy/benign/suspicious)", r1, res["level1"]["ci"])

    sus = e[e.l1 == "suspicious"].reset_index(drop=True)
    r2c = report(sus.l2, sus.l2_pred, L2_CLASSES)
    res["level2_conditional"] = r2c
    print_report("Level 2 CONDITIONAL (all true suspicious)", r2c)

    rh = report(e.flat, e.final_pred, FLAT_CLASSES)
    res["two_level_end_to_end"] = rh | {
        "ci": bootstrap_ci(e, "flat", "final_pred", FLAT_CLASSES),
        "oca_recall_ci": bootstrap_ci(e, "flat", "final_pred", FLAT_CLASSES, metric="recall:oca")}
    print_report("Two-level END-TO-END (routed, 4 classes)", rh, res["two_level_end_to_end"]["ci"])

    rf = report(e.flat, e.flat_pred, FLAT_CLASSES)
    res["flat"] = rf | {
        "ci": bootstrap_ci(e, "flat", "flat_pred", FLAT_CLASSES),
        "oca_recall_ci": bootstrap_ci(e, "flat", "flat_pred", FLAT_CLASSES, metric="recall:oca")}
    print_report("Flat 4-class (comparison)", rf, res["flat"]["ci"])

    lost = int(((e.l1 == "suspicious") & (e.l1_pred != "suspicious")).sum())
    print(f"\nRouting loss: {lost} of {int((e.l1 == 'suspicious').sum())} truly suspicious images "
          f"never reached Level 2")
    print(f"OCA recall  two-level {rh['per_class']['oca']['recall']:.3f} "
          f"CI {res['two_level_end_to_end']['oca_recall_ci']}  |  flat {rf['per_class']['oca']['recall']:.3f} "
          f"CI {res['flat']['oca_recall_ci']}  (n={rf['per_class']['oca']['n']})")

    # Shortcut check: is "healthy" recognised by camera / filename prefix instead of mucosa?
    h = e[e.l1 == "healthy"].copy()
    h["ok"] = h.l1_pred == "healthy"
    h["prefix"] = h.image_id.str[0]
    print("\nShortcut check, healthy recall by filename prefix (n):")
    print(h.groupby("prefix")["ok"].agg(["mean", "size"]).round(3).to_string())
    print("by device (top 6):")
    top = h["device"].value_counts().head(6).index
    print(h[h.device.isin(top)].groupby("device")["ok"].agg(["mean", "size"]).round(3).to_string())
    res["shortcut_prefix"] = h.groupby("prefix")["ok"].agg(["mean", "size"]).round(4).to_dict()

    out = P.derived_root / "cls" / "results"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"stageA_{args.model}_{args.eval}.json"
    f.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nsaved {f}")


if __name__ == "__main__":
    main()
