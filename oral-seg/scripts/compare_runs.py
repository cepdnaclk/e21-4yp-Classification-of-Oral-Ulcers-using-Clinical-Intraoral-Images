"""Compare experiments with the baseline, fairly (CLAUDE.md §8).

Reads:  <derived_root>/runs/*/config.json and eval_<split>/per_image.csv (from evaluate_seg.py)
Writes: <derived_root>/runs/comparison_<split>.csv
Run:    python scripts/compare_runs.py                 (validation; test only with --confirm-test)

Shown per experiment: Dice as mean ± SD over seeds, false positives on normal images, and the
difference from SEG-01 on the SAME images with a 95% CI from resampling patients.
Stops if runs differ in anything except their one planned change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.evaluate import bootstrap_ci  # noqa: E402
from oralseg.experiments import BASELINE_ID, load_experiments  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402

MUST_MATCH = ["dataset", "manifest_sha256", "split_sha256", "n_train", "n_val", "input_size", "loss", "epochs",
              "patience", "batch", "lr", "wd", "lr_patience", "lr_factor", "min_lr", "amp"]


def compare(cfgs: list[dict], scores: list[pd.DataFrame], n_boot: int = 1000) -> pd.DataFrame:
    """cfgs[i] is the config of the run that produced the per-image table scores[i]."""
    c = pd.DataFrame(cfgs)
    for k in MUST_MATCH:
        assert c[k].nunique(dropna=False) == 1, f"unfair comparison: runs differ in {k}: {c.groupby('exp')[k].unique().to_dict()}"
    dup = c[c.duplicated(["exp", "seed"], keep=False)]
    assert dup.empty, f"more than one run for {sorted(set(zip(dup.exp, dup.seed)))}; remove or move the extra runs"
    assert BASELINE_ID in set(c.exp), f"no evaluated {BASELINE_ID} run to compare with"
    seeds = c.groupby("exp")["seed"].apply(lambda s: tuple(sorted(s)))
    assert seeds.nunique() == 1, f"experiments used different seeds: {seeds.to_dict()}"

    s = pd.concat([d.assign(exp=k["exp"], seed=k["seed"]) for k, d in zip(cfgs, scores)])
    assert s.groupby(["exp", "seed"])["image_id"].apply(frozenset).nunique() == 1, "runs were scored on different images"
    les, nor = s[s.has_lesion.astype(bool)], s[~s.has_lesion.astype(bool)]
    img = les.groupby(["exp", "patient_id", "image_id"])["dice"].mean()  # average over seeds first
    base = img.loc[BASELINE_ID]
    rows = []
    for exp in c.exp.unique():
        per_seed = les[les.exp == exp].groupby("seed")["dice"].mean()
        d = (img.loc[exp] - base).rename("diff").reset_index()
        m, lo, hi = bootstrap_ci(d, "diff", n=n_boot)
        n = nor[nor.exp == exp]
        rows.append({"exp": exp, "seeds": len(per_seed), "params_M": round(c[c.exp == exp].n_params.iloc[0] / 1e6, 1),
                     "dice_mean": per_seed.mean(), "dice_sd_seeds": per_seed.std(),
                     "diff_vs_base": m, "diff_lo": lo, "diff_hi": hi,
                     "normal_fp_any": n["fp_any"].astype(float).mean() if len(n) else float("nan")})
    return pd.DataFrame(rows).sort_values("exp").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--confirm-test", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test:
        sys.exit("Refusing to compare on TEST without --confirm-test (final evaluation only, CLAUDE.md §5).")
    P, exps = load_paths(), load_experiments()
    cfgs, scores, waiting = [], [], []
    for f in sorted((P.derived_root / "runs").glob("*/config.json")):
        cfg = json.loads(f.read_text())
        if cfg["exp"] not in exps or cfg["overfit"]:
            continue
        csv = f.parent / f"eval_{a.split}" / "per_image.csv"
        if not csv.exists():
            waiting.append(f.parent.name)
            continue
        cfgs.append(cfg)
        scores.append(pd.read_csv(csv, dtype={"image_id": str, "patient_id": str}))
    if waiting:
        print("not evaluated yet, left out:", *waiting, sep="\n  ")
    if not cfgs:
        sys.exit("no evaluated runs yet")
    t = compare(cfgs, scores)
    t.insert(1, "change", [", ".join(f"{k}={v}" for k, v in exps[e]["change"].items()) or "baseline" for e in t.exp])
    out = P.derived_root / "runs" / f"comparison_{a.split}.csv"
    t.to_csv(out, index=False)
    if "demo" in P.dataset:
        print("!! DEMO DATASET: pipeline test only, not a result.")
    print(t.round(3).to_string(index=False))
    if t.seeds.min() < 3:
        print("!! fewer than 3 seeds: seed-to-seed variation is not measured properly yet")
    print("A difference is only convincing if its interval (diff_lo..diff_hi) excludes 0 AND it is larger than the seed SD.\n"
          f"{len(t) - 1} comparisons are made at once, so expect some chance findings.\nwrote {out}")


if __name__ == "__main__":
    main()
