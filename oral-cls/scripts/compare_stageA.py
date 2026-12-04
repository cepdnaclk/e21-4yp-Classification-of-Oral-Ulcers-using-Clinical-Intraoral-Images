"""Print one comparison table of the three encoders from saved Stage A results."""
from __future__ import annotations

import argparse
import json

from oralseg.paths import load_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="val", choices=["val", "test"])
    args = ap.parse_args()
    d = load_paths().derived_root / "cls" / "results"
    rows = []
    for m in ["resnet50", "efficientnet_b0", "convnext_tiny"]:
        f = d / f"stageA_{m}_{args.eval}.json"
        if not f.exists():
            print(f"(missing {f.name})")
            continue
        r = json.loads(f.read_text())
        rows.append((m, r["level1"]["macro_f1"], r["level1"]["ci"],
                     r["level2_conditional"]["macro_f1"],
                     r["two_level_end_to_end"]["macro_f1"], r["two_level_end_to_end"]["ci"],
                     r["flat"]["macro_f1"],
                     r["two_level_end_to_end"]["per_class"]["oca"]["recall"],
                     r["flat"]["per_class"]["oca"]["recall"]))
    print(f"Stage A (frozen encoder + logistic head), eval={args.eval}\n")
    print(f"{'model':<16}{'L1 F1 [95% CI]':<24}{'L2 cond F1':<12}{'2-level F1 [95% CI]':<26}"
          f"{'flat F1':<9}{'OCA rec 2L':<11}{'OCA rec flat'}")
    for m, a, aci, b, c, cci, fl, o2, of in rows:
        print(f"{m:<16}{a:.3f} [{aci[0]:.3f},{aci[1]:.3f}]   {b:<12.3f}{c:.3f} [{cci[0]:.3f},{cci[1]:.3f}]"
              f"      {fl:<9.3f}{o2:<11.3f}{of:.3f}")


if __name__ == "__main__":
    main()
