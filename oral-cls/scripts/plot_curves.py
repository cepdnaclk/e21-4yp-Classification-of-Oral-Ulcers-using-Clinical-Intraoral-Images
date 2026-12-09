"""Draw training curves (loss and accuracy per epoch) for finished runs.

For each run: left panel = training vs validation loss, right panel = training
accuracy, validation accuracy and validation macro F1. Grey band = head-only
warm-up epochs (backbone frozen). Dot = the epoch whose weights were kept.

Output: <derived_root>/cls/figures/curves_<run_id>.png
Usage:  python scripts/plot_curves.py                 # all Level 1 runs
        python scripts/plot_curves.py --pattern "l1_resnet50_*"
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from oralseg.paths import load_paths  # noqa: E402

BLUE, ORANGE, GREY, INK = "#1F5F8B", "#D9822B", "#E6E2D8", "#14213D"


def plot_run(run_dir, out_dir) -> None:
    h = pd.read_csv(run_dir / "history.csv")
    if "val_loss" not in h.columns:
        print(f"skip {run_dir.name}: made before validation loss was logged")
        return
    cfg = json.loads((run_dir / "config.json").read_text())
    best = cfg.get("best_epoch")
    nfz = int(h["frozen"].sum())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)
    for ax in (a1, a2):
        if nfz:
            ax.axvspan(0.5, nfz + 0.5, color=GREY, label="head-only warm-up")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", color=GREY)
    a1.plot(h.epoch, h.train_loss, color=ORANGE, lw=2.5, label="training loss")
    a1.plot(h.epoch, h.val_loss, color=BLUE, lw=2.5, label="validation loss")
    a1.set_title("Loss", color=INK)
    a2.plot(h.epoch, h.train_acc, color=ORANGE, lw=2.5, label="training accuracy (augmented)")
    a2.plot(h.epoch, h.val_acc, color=BLUE, lw=2.5, label="validation accuracy")
    a2.plot(h.epoch, h.val_macro_f1, color=BLUE, lw=2, ls="--", label="validation macro F1")
    if best:
        b = h[h.epoch == best].iloc[0]
        a1.plot(best, b.val_loss, "o", color=BLUE, ms=8)
        a2.plot(best, b.val_macro_f1, "o", color=BLUE, ms=8)
    a2.set_ylim(0, 1)
    a2.set_title("Accuracy and macro F1", color=INK)
    for ax in (a1, a2):
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.suptitle(f"{cfg['run_id']}   (aug={cfg.get('aug', 'on')}, weighted loss={cfg.get('weighted', 'on')}, "
                 f"best epoch {best})", color=INK, fontsize=11)
    plt.tight_layout()
    f = out_dir / f"curves_{cfg['run_id']}.png"
    plt.savefig(f)
    plt.close(fig)
    print(f"saved {f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="l1_*")
    a = ap.parse_args()
    P = load_paths()
    runs = P.derived_root / "cls" / "runs"
    out = P.derived_root / "cls" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(runs.glob(a.pattern)):
        if (d / "history.csv").exists():
            plot_run(d, out)


if __name__ == "__main__":
    main()
