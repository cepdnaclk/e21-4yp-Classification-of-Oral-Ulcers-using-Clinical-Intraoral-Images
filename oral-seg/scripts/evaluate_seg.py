"""Step 9: evaluate a trained segmentation run at ORIGINAL image resolution.

Reads:  <run>/config.json + <run>/best.pt, manifest, split, cache, masks_v0/lesion (instance ids)
Writes: <run>/eval_<split>/per_image.csv    one row per image (all metrics)
                           per_lesion.csv   one row per reference lesion (size, detected, coverage)
                           report.txt       summary tables with 95% CIs (bootstrap over patients)
                           gallery/index.html  local picture gallery: random per size group, normal,
                                               best, worst (red = prediction, yellow = reference)
Every metric is computed for the RAW prediction and after Step 10 cleaning (fill holes +
remove regions < min area from TRAINING lesion sizes), and both are reported side by side.
Run:    .venv/bin/python scripts/evaluate_seg.py --run <run_dir>               (validation)
        .venv/bin/python scripts/evaluate_seg.py --run <run_dir> --split test --confirm-test
The TEST split is for the single final evaluation only; it needs --confirm-test.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.data import cache_paths, cache_root  # noqa: E402
from oralseg.evaluate import (SIZE_LABELS, bootstrap_ci, predict_threshold, score_image,  # noqa: E402
                              size_bins, to_original)
from oralseg.infer import (letterbox_boxes, load_run, pick_device, predict, split_table,  # noqa: E402
                           training_lesion_sizes)
from oralseg.postprocess import clean, min_area_from_training  # noqa: E402
from oralseg.manifest import is_normal  # noqa: E402
from oralseg.masks import load_mask, mask_path  # noqa: E402
from oralseg.metrics import THRESHOLD  # noqa: E402
from oralseg.paths import load_dataset_cfg, load_paths  # noqa: E402
from oralseg.viz import prediction_panel  # noqa: E402

P = load_paths()


def score_job(job: dict) -> tuple[dict, list[dict]]:
    inst = load_mask(mask_path(P.derived_root, "lesion", job["image_id"]))
    assert inst.shape == (job["h"], job["w"]), f"{job['image_id']}: mask {inst.shape} != manifest {(job['h'], job['w'])}"
    prob = to_original(job["prob"].astype(np.float32), job["box"], job["h"], job["w"])
    raw = predict_threshold(prob)
    row, les = score_image(raw, inst)
    crow, cles = score_image(clean(raw, job["min_area_pct"]), inst)
    row.update({f"clean_{k}": v for k, v in crow.items() if k != "has_lesion"})
    for l, cl in zip(les, cles):
        l["clean_detected"], l["clean_covered_frac"] = cl["detected"], cl["covered_frac"]
    row["image_id"] = job["image_id"]
    for l in les:
        l["image_id"] = job["image_id"]
    return row, les


def fmt(m, lo, hi, d=3) -> str:
    return "n/a" if m != m else f"{m:.{d}f} ({lo:.{d}f}-{hi:.{d}f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--per-group", type=int, default=8, help="images per gallery section")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test:
        sys.exit("Refusing to evaluate on TEST without --confirm-test (final evaluation only, CLAUDE.md §5).")

    dcfg = load_dataset_cfg(P.dataset)
    dev = pick_device(a.device)
    tab = split_table(P.derived_root, a.split)
    out = a.run / f"eval_{a.split}"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- inference (512 letterbox)
    model, ck, cfg = load_run(a.run, a.ckpt, dev)
    probs = predict(model, tab, P.derived_root, dev, a.batch)
    print(f"inference done: {len(probs)} images ({a.split}) with {a.ckpt} (epoch {ck.get('epoch')}) on {dev}")

    # ---------------------------------------------------------------- scoring at original resolution
    tr_img_pct, tr_les_pct = training_lesion_sizes(P.derived_root)
    min_area = min_area_from_training(tr_les_pct)
    boxes = letterbox_boxes(tab)
    jobs = [{"image_id": r.image_id, "prob": probs[r.image_id], "h": int(r.height), "w": int(r.width),
             "box": boxes[(r.cache_h, r.cache_w)], "min_area_pct": min_area} for r in tab.itertuples()]
    rows, lrows = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for r, l in ex.map(score_job, jobs, chunksize=4):
            rows.append(r)
            lrows += l
    cat = dcfg["category_col"]
    keep = ["image_id", "patient_id", "device", "level1_label"] + ([cat] if cat not in ("level1_label",) else [])
    img = pd.DataFrame(rows).merge(tab[keep], on="image_id")
    les = pd.DataFrame(lrows).merge(tab[["image_id", "patient_id"]], on="image_id")
    assert (img.has_lesion == ~is_normal(img)).all(), "mask emptiness disagrees with level1_label"

    # size groups: tertiles from TRAINING data (fixed before looking at these results)
    ib, lb = size_bins(tr_img_pct), size_bins(tr_les_pct)
    img["size_group"] = pd.cut(img["ref_pct"], ib, labels=SIZE_LABELS)
    les["size_group"] = pd.cut(les["lesion_pct"], lb, labels=SIZE_LABELS)
    img.to_csv(out / "per_image.csv", index=False)
    les.to_csv(out / "per_lesion.csv", index=False)

    # ---------------------------------------------------------------- report
    L, N = img[img.has_lesion].copy(), img[~img.has_lesion].copy()
    for c in ("empty_pred", "clean_empty_pred"):
        L[c] = L[c].astype(float)
    for c in ("fp_any", "clean_fp_any"):
        N[c] = N[c].astype(float)
    for c in ("detected", "clean_detected"):
        les[c] = les[c].astype(float)
    B = dict(n=a.n_boot)

    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"STEP 9 EVALUATION | run {a.run.name} | {a.ckpt} (epoch {ck.get('epoch')}) | split {a.split}")
        print(f"dataset {P.dataset} | threshold {THRESHOLD} (fixed) | original resolution | "
              f"95% CI = bootstrap over patients, {a.n_boot} resamples")
        if "demo" in P.dataset:
            print("!! DEMO DATASET: pipeline test only. Never report these numbers as ulcer results (CLAUDE.md §3).")
        print(f"\nimages {len(img)} (lesion {len(L)}, normal {len(N)}) | patients {img.patient_id.nunique()} | "
              f"reference lesions {len(les)}")

        print("\n1. LESION IMAGES (per image, then averaged)")
        for col, name, d in [("dice", "Dice", 3), ("iou", "IoU", 3), ("hd95_px", "HD95 px", 1),
                             ("hd95_pct_diag", "HD95 % of diagonal", 2), ("empty_pred", "nothing predicted", 3)]:
            print(f"   {name:22s} {fmt(*bootstrap_ci(L, col, **B), d=d)}")
        print(f"   (HD95 is undefined when nothing is predicted: {int(L.empty_pred.sum())} images excluded from HD95)")

        print("\n2. BY LESION SIZE (image's total lesion area, % of image; cut-offs = training tertiles "
              f"{ib[1]:.2f}% / {ib[2]:.2f}%)")
        print(f"   {'group':8s} {'n':>4s}  {'Dice':24s} {'nothing predicted':24s}")
        for g in SIZE_LABELS:
            s = L[L.size_group == g]
            print(f"   {g:8s} {len(s):4d}  {fmt(*bootstrap_ci(s, 'dice', **B)):24s} "
                  f"{fmt(*bootstrap_ci(s, 'empty_pred', **B)):24s}")

        print("\n3. LESION-LEVEL DETECTION (each reference lesion; detected = any overlap; cut-offs = training "
              f"lesion tertiles {lb[1]:.2f}% / {lb[2]:.2f}%)")
        print(f"   all      {len(les):4d}  {fmt(*bootstrap_ci(les, 'detected', **B))}")
        for g in SIZE_LABELS:
            s = les[les.size_group == g]
            print(f"   {g:8s} {len(s):4d}  {fmt(*bootstrap_ci(s, 'detected', **B))}")
        print(f"   median coverage of detected lesions: {les.loc[les.detected == 1, 'covered_frac'].median():.3f}")

        print("\n4. NORMAL IMAGES (should be empty)")
        print(f"   any predicted pixel     {fmt(*bootstrap_ci(N, 'fp_any', **B))}")
        print(f"   predicted area % image  {fmt(*bootstrap_ci(N.assign(p=100 * N.fp_frac), 'p', **B), d=3)}")
        fl = N.loc[N.fp_any == 1, "fp_largest_pct"]
        if len(fl):
            print(f"   largest false region, % of image (images with FP): median {fl.median():.4f}  "
                  f"p90 {fl.quantile(.9):.4f}  max {fl.max():.4f}   -> input for Step 10 min-area")
        print("   by device (shortcut-learning check, CLAUDE.md §3):")
        print("   " + N.groupby("device").agg(n=("fp_any", "size"), fp_any=("fp_any", "mean"))
              .sort_values("n", ascending=False).round(3).to_string().replace("\n", "\n   "))

        if cat != "level1_label":
            print(f"\n5. BY {cat} (lesion images: Dice; normal: any FP)")
            for k, s in img.groupby(cat):
                if s.has_lesion.any():
                    print(f"   {str(k):10s} n={len(s):4d}  Dice {fmt(*bootstrap_ci(s[s.has_lesion], 'dice', **B))}")
                else:
                    print(f"   {str(k):10s} n={len(s):4d}  any FP {fmt(*bootstrap_ci(s.assign(f=s.fp_any.astype(float)), 'f', **B))}")
        print(f"\n6. STEP 10 CLEANING: raw vs cleaned (fill holes + remove regions < {min_area:.4f}% of image;")
        print(f"   min area = {0.5:g} x 1st percentile of TRAINING lesion sizes, fixed before these results)")
        print(f"   {'measure':34s} {'raw':24s} {'cleaned':24s}")
        for name, df, col in [("Dice (lesion images)", L, "dice"), ("nothing predicted (lesion images)", L, "empty_pred"),
                              ("lesions detected (all)", les, "detected"),
                              ("lesions detected (small)", les[les.size_group == "small"], "detected"),
                              ("normal: any predicted pixel", N, "fp_any")]:
            print(f"   {name:34s} {fmt(*bootstrap_ci(df, col, **B)):24s} {fmt(*bootstrap_ci(df, 'clean_' + col, **B)):24s}")
        nr = N.assign(a=100 * N.fp_frac, b=100 * N.clean_fp_frac)
        print(f"   {'normal: predicted area % image':34s} {fmt(*bootstrap_ci(nr, 'a', **B)):24s} {fmt(*bootstrap_ci(nr, 'b', **B)):24s}")
        lost = les[(les.detected == 1) & (les.clean_detected == 0)]
        print(f"   real lesions LOST by cleaning: {len(lost)} (sizes % of image: "
              f"{', '.join(f'{v:.3f}' for v in lost.lesion_pct.head(10)) or '-'})")

        print("\nNOT reported on purpose: pixel accuracy (95%+ is reachable by predicting nothing).")
    text = buf.getvalue()
    (out / "report.txt").write_text(text)
    print(text)

    # ---------------------------------------------------------------- picture gallery (LOCAL ONLY)
    # Drawn from the 1024 cache (panels are <=900 px wide anyway): faster, and needs no
    # access to the originals. Metrics above are computed at ORIGINAL resolution.
    rng = np.random.default_rng(0)
    pick = lambda ids, k: list(rng.choice(list(ids), size=min(k, len(ids)), replace=False))  # noqa: E731
    k = a.per_group
    sections = [
        ("Random small lesions", f"Typical results on the hardest group (< {ib[1]:.2f}% of image).",
         pick(L[L.size_group == "small"].image_id, k)),
        ("Random medium lesions", "", pick(L[L.size_group == "medium"].image_id, k)),
        ("Random large lesions", "", pick(L[L.size_group == "large"].image_id, k)),
        ("Random normal images", "Should show NO red at all.", pick(N.image_id, k)),
        ("Best lesion results", "Highest Dice.", list(L.nlargest(k, "dice").image_id)),
        ("Worst lesion results", "Lowest Dice: look for small lesions, glare, odd angles, annotation doubts.",
         list(L.nsmallest(k, "dice").image_id)),
        ("Worst normal images", "Largest false-positive area.", list(N.nlargest(k, "fp_frac").image_id)),
    ]
    t, ir = tab.set_index("image_id"), img.set_index("image_id")
    cp = cache_root(P.derived_root)
    gdir = out / "gallery"
    gdir.mkdir(exist_ok=True)
    done = set()
    for _, _, ids in sections:
        for iid in ids:
            if iid in done:
                continue
            done.add(iid)
            r, row = t.loc[iid], ir.loc[iid]
            paths = cache_paths(cp, iid)
            im = cv2.cvtColor(cv2.imread(str(paths["image"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            inst = cv2.imread(str(paths["lesion"]), cv2.IMREAD_UNCHANGED)
            ch, cw = inst.shape
            pred = predict_threshold(to_original(probs[iid].astype(np.float32),
                                                 boxes[(int(r.cache_h), int(r.cache_w))], ch, cw))
            tag = (f"Dice {row.dice:.2f} | {row.size_group}" if row.has_lesion
                   else f"normal | false area {100 * row.fp_frac:.2f}% of image")
            pan = prediction_panel(im, inst > 0, pred, f"{iid} | {tag}")
            cv2.imwrite(str(gdir / f"{iid}.jpg"), cv2.cvtColor(pan, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

    import html
    parts = ["<!doctype html><meta charset=utf-8><title>Predictions (LOCAL ONLY)</title>",
             "<style>body{font-family:system-ui;margin:16px;background:#111;color:#eee}"
             "img{max-width:100%;margin:6px 0;border:1px solid #333}h2{margin-top:32px}"
             ".k{color:#f66}.y{color:#fd0}</style>",
             f"<h1>{html.escape(a.run.name)} &middot; {a.split}</h1>",
             "<p>Left: photo. Right: <span class=k>red fill = model prediction</span>, "
             "<span class=y>yellow outline = clinician reference</span>. "
             "Patient images: keep on this computer, never upload or share.</p>",
             f"<pre>{html.escape(text)}</pre>"]
    for title, note, ids in sections:
        parts.append(f"<h2>{html.escape(title)} ({len(ids)})</h2><p>{html.escape(note)}</p>")
        parts += [f'<img loading=lazy src="{html.escape(i)}.jpg">' for i in ids]
    (gdir / "index.html").write_text("\n".join(parts))
    print(f"wrote {out}/(per_image.csv, per_lesion.csv, report.txt)")
    print(f"gallery ({len(done)} images): open {gdir / 'index.html'}")

if __name__ == "__main__":
    main()
