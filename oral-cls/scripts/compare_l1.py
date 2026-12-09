"""Compare Level 1 (healthy / benign / suspicious) runs: augmentation x weighted loss x encoder.

Reads every finished run named l1_<model>_aug<0|1>_w<0|1>_s<seed>_<size>.
Per run: accuracy, macro F1 (+ patient-bootstrap 95% CI), per-class accuracy (= recall),
healthy accuracy WITHOUT the C-prefix (Samsung) images, best epoch.
Then mean +- SD over seeds for each configuration.

Outputs in <derived_root>/cls/results/ and /figures/:
  l1_runs.csv, l1_summary.csv, l1_comparison.png, l1_confusion_<model>.png
Usage: python scripts/compare_l1.py
"""
from __future__ import annotations

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from oralcls.data import L1_CLASSES  # noqa: E402
from oralcls.metrics import bootstrap_ci  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402

NAME = re.compile(r"l1_(?P<model>.+)_aug(?P<aug>[01])_w(?P<w>[01])_s(?P<seed>\d+)_(?P<size>\d+)$")
LABEL = {("1", "1"): "aug + weighted", ("1", "0"): "aug only", ("0", "1"): "weighted only",
         ("0", "0"): "neither"}
ORDER = ["neither", "aug only", "weighted only", "aug + weighted"]


def main() -> None:
    P = load_paths()
    runs = P.derived_root / "cls" / "runs"
    rows, cms = [], {}
    for d in sorted(runs.iterdir()):
        m = NAME.match(d.name)
        if not m or not (d / "preds_val.csv").exists() or not (d / "config.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        if "best_epoch" not in cfg:
            continue                                     # unfinished
        p = pd.read_csv(d / "preds_val.csv", dtype={"image_id": str})
        p["pred"] = np.array(L1_CLASSES)[p[[f"p_{c}" for c in L1_CLASSES]].to_numpy().argmax(1)]
        rec = {c: float((p.loc[p.l1 == c, "pred"] == c).mean()) for c in L1_CLASSES}
        nc = p[(p.l1 == "healthy") & (p.image_id.str[0] != "C")]
        cfgname = LABEL[(m["aug"], m["w"])]
        n_img, n_pat = len(p), p.patient_id.nunique()
        rows.append({"run": d.name, "model": m["model"], "config": cfgname, "seed": int(m["seed"]),
                     "best_epoch": cfg["best_epoch"],
                     "accuracy": float((p.pred == p.l1).mean()),
                     "macro_f1": f1_score(p.l1, p.pred, labels=L1_CLASSES, average="macro"),
                     "macro_f1_ci": bootstrap_ci(p, "l1", "pred", L1_CLASSES),
                     **{f"acc_{c}": v for c, v in rec.items()},
                     "acc_healthy_without_C": float((nc.pred == "healthy").mean())})
        cms.setdefault((m["model"], cfgname), []).append(confusion_matrix(p.l1, p.pred, labels=L1_CLASSES))
    if not rows:
        raise SystemExit("no finished Level 1 runs found")
    r = pd.DataFrame(rows)
    out = P.derived_root / "cls" / "results"
    figs = P.derived_root / "cls" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "l1_runs.csv", index=False)

    metrics = ["accuracy", "macro_f1", "acc_healthy", "acc_benign", "acc_suspicious", "acc_healthy_without_C"]
    g = r.groupby(["model", "config"])
    s = g[metrics].agg(["mean", "std"]).round(3)
    s[("n_seeds", "")] = g.size()
    s.to_csv(out / "l1_summary.csv")

    pd.set_option("display.width", 200)
    print(f"Level 1, validation set ({n_img} images / {n_pat} patients). Per-class accuracy = recall.\n")
    show = r[["model", "config", "seed", "best_epoch", "accuracy", "macro_f1", "macro_f1_ci",
              "acc_healthy", "acc_benign", "acc_suspicious", "acc_healthy_without_C"]].copy()
    show["config"] = pd.Categorical(show["config"], ORDER, ordered=True)
    print(show.sort_values(["model", "config", "seed"]).round(3).to_string(index=False))
    print("\nMean (SD) over seeds:")
    print(s.to_string())

    # bar chart: macro F1 and per-class accuracy per configuration
    models = sorted(r.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.8), dpi=150, squeeze=False)
    cols = {"macro_f1": "#14213D", "acc_healthy": "#A9C3D6", "acc_benign": "#6E9CC0", "acc_suspicious": "#1F5F8B"}
    for ax, mdl in zip(axes[0], models):
        sub = r[r.model == mdl]
        cfgs = [c for c in ORDER if c in set(sub.config)]
        x = np.arange(len(cfgs))
        w = 0.2
        for i, (k, col) in enumerate(cols.items()):
            mean = [sub[sub.config == c][k].mean() for c in cfgs]
            sd = [sub[sub.config == c][k].std() if (sub.config == c).sum() > 1 else 0 for c in cfgs]
            ax.bar(x + (i - 1.5) * w, mean, w, yerr=sd, color=col, capsize=3,
                   label=k.replace("acc_", "accuracy: ").replace("macro_f1", "macro F1"))
        ax.set_xticks(x)
        ax.set_xticklabels(cfgs)
        ax.set_ylim(0, 1)
        ax.set_title(mdl)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E6E2D8")
        ax.set_axisbelow(True)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(figs / "l1_comparison.png")
    plt.close(fig)

    # confusion matrices (summed over seeds), one figure per model
    for mdl in models:
        cfgs = [c for c in ORDER if (mdl, c) in cms]
        fig, axes = plt.subplots(1, len(cfgs), figsize=(4.2 * len(cfgs), 4), dpi=150, squeeze=False)
        for ax, c in zip(axes[0], cfgs):
            cm = sum(cms[(mdl, c)])
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] / cm[i].sum() > 0.5 else "#14213D")
            ax.set_xticks(range(3), L1_CLASSES, fontsize=8)
            ax.set_yticks(range(3), L1_CLASSES, fontsize=8)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{c} (n seeds={len(cms[(mdl, c)])})", fontsize=10)
        fig.suptitle(f"Level 1 confusion matrices, {mdl}, validation")
        plt.tight_layout()
        plt.savefig(figs / f"l1_confusion_{mdl}.png")
        plt.close(fig)
    print(f"\nsaved tables in {out} and figures in {figs}")


if __name__ == "__main__":
    main()
