"""Step 5: overlay masks on images for visual QC, plus a local HTML gallery and review sheet.

Reads:  manifest_v0.csv, masks_v0/{lesion,cavity}, mask_stats_v0.csv, lesion_instances_v0.csv
Writes: <derived_root>/overlays_v0/img/<image_id>.jpg   [original | overlay]
        <derived_root>/overlays_v0/index.html          local gallery (open in a browser)
        <derived_root>/overlays_v0/review_v0.csv        fill in: verdict = ok / bad / unsure
Run:    .venv/bin/python scripts/make_overlays.py [--random-per-class 25] [--all]
Everything stays on this Mac. Do NOT upload the gallery anywhere (patient images).
"""
from __future__ import annotations

import argparse
import html
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.io import load_image  # noqa: E402
from oralseg.masks import load_mask, mask_path  # noqa: E402
from oralseg.paths import load_dataset_cfg, load_paths  # noqa: E402
from oralseg.viz import panel  # noqa: E402

P = load_paths()
CFG = load_dataset_cfg(P.dataset)
CAT = CFG["category_col"]
OUT = P.derived_root / "overlays_v0"
SEED = 0

GROUPS = [  # (key, heading, what to look for)
    ("critical", "1. Critical flags",
     (CFG["review_note"] + " " if CFG["review_note"] else "") +
     "Big self-intersection fixes: does the red fill match the lesion (no missing lobe, no extra area)? "
     "Dropped clicks: is anything real missing?"),
    ("selfx", "2. Other self-intersecting outlines (small fixes)",
     "Red fill should follow the yellow edge with no holes or spill."),
    ("exif", "3. All EXIF-rotated images",
     "THE rotation test: masks must sit on the lesion, not sideways or mirrored."),
    ("small", "4. Smallest lesions",
     "Is the tiny outline on a real lesion? These set the post-processing minimum area."),
    ("random", "5. Random sample per class",
     "General alignment check. Normal images: no red, green outline around the mouth."),
]


def render(job: dict) -> str:
    iid = job["image_id"]
    dst = OUT / "img" / f"{iid}.jpg"
    if dst.exists() and not job["overwrite"]:
        return iid
    img = load_image(P.images_dir / job["orig_path"])
    les = load_mask(mask_path(P.derived_root, "lesion", iid))
    cav = load_mask(mask_path(P.derived_root, "cavity", iid))
    title = f"{iid} | {job['cat']} | lesions={job['n']} | EXIF={job['exif']} | {job['flag']}"
    pan = panel(img, les, cav, title)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), cv2.cvtColor(pan, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return iid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-per-class", type=int, default=25)
    ap.add_argument("--n-small", type=int, default=20)
    ap.add_argument("--all", action="store_true", help="render every included image")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    man = pd.read_csv(P.derived_root / "manifest" / "manifest_v0.csv", dtype={"image_id": str})
    man = man[man["include"]].set_index("image_id")
    root = P.derived_root / "masks_v0"
    st = pd.read_csv(root / "mask_stats_v0.csv", dtype={"image_id": str}).set_index("image_id")
    ins = pd.read_csv(root / "lesion_instances_v0.csv", dtype={"image_id": str})

    big_fix = ins[(ins.self_crossings > 0) &
                  ((ins.own_px - ins.poly_area).abs() / ins.poly_area.clip(lower=1) > 0.10)].image_id
    critical = set(st.index[(st.note.fillna("") != "") | (st.degenerate_dropped > 0) |
                            (st.lesion_outside_cavity_pct > 50)]) | set(big_fix)
    selfx = set(st.index[st.self_intersecting > 0]) - critical
    exif = set(man.index[man.exif_orientation != 1])
    small = set(ins.groupby("image_id").own_px.min().nsmallest(args.n_small).index)
    rng = np.random.default_rng(SEED)
    rand = set()
    for _, g in man.groupby(CAT):
        rand |= set(rng.choice(g.index, size=min(args.random_per_class, len(g)), replace=False))
    groups = {"critical": critical, "selfx": selfx, "exif": exif, "small": small, "random": rand}
    if args.all:
        groups["all"] = set(man.index)

    def flag(i: str) -> str:
        r = st.loc[i]
        f = []
        if isinstance(r.note, str) and r.note:
            f.append(r.note)
        if r.degenerate_dropped:
            f.append(f"dropped_clicks={r.degenerate_dropped}")
        if r.self_intersecting:
            f.append(f"self_x={r.self_intersecting}")
        return " ".join(f) or "-"

    todo = sorted(set().union(*groups.values()))
    jobs = [{"image_id": i, "orig_path": man.at[i, "orig_path"], "cat": man.at[i, CAT],
             "n": int(st.at[i, "n_lesions"]), "exif": int(man.at[i, "exif_orientation"]), "flag": flag(i),
             "overwrite": args.overwrite} for i in todo]
    print(f"rendering {len(jobs)} overlays -> {OUT / 'img'}")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        list(ex.map(render, jobs, chunksize=4))

    # ---- review sheet (keeps any verdicts already entered)
    rev_path = OUT / "review_v0.csv"
    in_groups = {i: ",".join(k for k, s in groups.items() if i in s) for i in todo}
    rev = pd.DataFrame({"image_id": todo, "groups": [in_groups[i] for i in todo],
                        CAT: [man.at[i, CAT] for i in todo],
                        "flags": [flag(i) for i in todo], "verdict": "", "comment": ""})
    if rev_path.exists():
        old = pd.read_csv(rev_path, dtype=str).fillna("").set_index("image_id")
        for c in ("verdict", "comment"):
            rev[c] = rev.image_id.map(old[c]).fillna("")
    rev.to_csv(rev_path, index=False)

    # ---- local HTML gallery
    heads = {k: (h, w) for k, h, w in GROUPS}
    heads["all"] = ("6. All included images", "")
    parts = ["<!doctype html><meta charset=utf-8><title>Mask QC v0 (LOCAL ONLY)</title>",
             "<style>body{font:14px system-ui;background:#111;color:#ddd;margin:16px}"
             "img{max-width:100%;display:block;margin:4px 0 18px}h2{color:#fff;border-top:1px solid #444;padding-top:12px}"
             ".hint{color:#aaa}.legend span{padding:2px 8px;margin-right:8px;border-radius:3px}</style>",
             "<h1>Mask QC v0 &mdash; local only, do not upload</h1>",
             "<p class=legend><span style='background:#ff2828'>lesion fill</span>"
             "<span style='background:#ffe600;color:#000'>lesion edge + number</span>"
             "<span style='background:#00e600;color:#000'>oral cavity edge</span></p>",
             f"<p>Record verdicts in <code>{html.escape(str(rev_path))}</code> (ok / bad / unsure).</p><ul>"]
    for k in groups:
        parts.append(f"<li><a href='#{k}' style='color:#8cf'>{heads[k][0]}</a> ({len(groups[k])})</li>")
    parts.append("</ul>")
    for k, ids in groups.items():
        h, w = heads[k]
        parts.append(f"<h2 id={k}>{h} ({len(ids)})</h2><p class=hint>{html.escape(w)}</p>")
        for i in sorted(ids):
            parts.append(f"<div>{html.escape(i)}</div><img loading=lazy src='img/{html.escape(i)}.jpg'>")
    (OUT / "index.html").write_text("\n".join(parts))

    for k, s in groups.items():
        print(f"  {k:8} {len(s)}")
    print(f"gallery: {OUT / 'index.html'}")
    print(f"review sheet: {rev_path}")


if __name__ == "__main__":
    main()
