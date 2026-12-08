"""Step 4: rasterise JSON polygons into lesion (instance) and oral-cavity masks.

Reads:  manifest_v0.csv, Annotation.json, images (only to verify size via load_image)
Writes: <derived_root>/masks_v0/lesion/<image_id>.png   0 = bg, 1..N = lesion instances
        <derived_root>/masks_v0/cavity/<image_id>.png   0/1
        <derived_root>/masks_v0/mask_stats_v0.csv       one row per image
        <derived_root>/masks_v0/lesion_instances_v0.csv one row per lesion
Run:    .venv/bin/python scripts/make_masks.py [--workers 8]
Raw data is never modified. Prints counts only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.io import load_image  # noqa: E402
from oralseg.masks import load_mask, mask_dir, mask_path, rasterize_instances, rasterize_union, save_mask  # noqa: E402
from oralseg.manifest import is_normal  # noqa: E402
from oralseg.paths import load_dataset_cfg, load_paths  # noqa: E402

LESION, CAVITY = 1, 2
P = load_paths()


def process(job: dict) -> tuple[dict, list[dict]]:
    iid, h, w = job["image_id"], int(job["height"]), int(job["width"])

    # Real check of the EXIF path: the decoded upright image must match the manifest size.
    img_hw = load_image(P.images_dir / job["orig_path"]).shape[:2]

    inst, info, dropped = rasterize_instances(job["lesion_segs"], h, w)
    cav = rasterize_union(job["cavity_segs"], h, w)
    lp, cp = mask_path(P.derived_root, "lesion", iid), mask_path(P.derived_root, "cavity", iid)
    save_mask(lp, inst)
    save_mask(cp, cav)
    # Round-trip check: what is on disk is exactly what we drew.
    rt_ok = np.array_equal(load_mask(lp), inst) and np.array_equal(load_mask(cp), cav)

    les = inst > 0
    les_px = int(les.sum())
    outside = int((les & (cav == 0)).sum())
    own = [d["own_px"] for d in info]
    row = {
        "image_id": iid,
        "img_hw_matches": tuple(img_hw) == (h, w),
        "roundtrip_ok": rt_ok,
        "n_lesions": len(info),
        "degenerate_dropped": dropped,
        "self_intersecting": sum(d["self_crossings"] > 0 for d in info),
        "lesion_px": les_px,
        "lesion_pct": 100 * les_px / (h * w),
        "min_lesion_px": min(own) if own else 0,
        "max_lesion_px": max(own) if own else 0,
        "overlap_px": sum(own) - les_px,
        "hidden_lesions": sum(d["visible_px"] == 0 for d in info),
        "cavity_px": int(cav.sum()),
        "cavity_pct": 100 * cav.sum() / (h * w),
        "lesion_outside_cavity_px": outside,
        "lesion_outside_cavity_pct": 100 * outside / les_px if les_px else 0.0,
        "lesion_values": ",".join(map(str, np.unique(inst))),
    }
    # Shoelace area is only a valid reference for simple (non-self-intersecting) polygons.
    inst_rows = [{"image_id": iid, **d,
                  "raster_vs_poly_pct": 100 * (d["own_px"] - d["poly_area"]) / d["poly_area"]
                  if d["self_crossings"] == 0 else np.nan} for d in info]
    return row, inst_rows


def dist(s: pd.Series) -> str:
    q = s.astype(float).quantile([0, .05, .5, .95, 1]).round(2).tolist()
    return f"min={q[0]} p5={q[1]} median={q[2]} p95={q[3]} max={q[4]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    P.check()
    man = pd.read_csv(P.derived_root / "manifest" / "manifest_v0.csv", dtype={"image_id": str})
    excl = man[~man["include"]]
    print(f"skipping {len(excl)} excluded images:", excl["exclude_reason"].value_counts().to_dict())
    man = man[man["include"]].reset_index(drop=True)
    d = json.loads(P.annotations_json.read_text())
    segs = defaultdict(lambda: {LESION: [], CAVITY: []})
    for a in sorted(d["annotations"], key=lambda a: a["id"]):
        segs[a["image_id"]][a["category_id"]].append(a["segmentation"])

    jobs = [{"image_id": r.image_id, "orig_path": r.orig_path, "height": r.height, "width": r.width,
             "lesion_segs": segs[r.json_image_id][LESION], "cavity_segs": segs[r.json_image_id][CAVITY]}
            for r in man.itertuples()]
    for k in ("lesion", "cavity"):
        mask_dir(P.derived_root, k).mkdir(parents=True, exist_ok=True)

    rows, inst_rows = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (row, ir) in enumerate(ex.map(process, jobs, chunksize=8), 1):
            rows.append(row)
            inst_rows += ir
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    cat = load_dataset_cfg(P.dataset)["category_col"]
    st = pd.DataFrame(rows).merge(man[["image_id", "level1_label", cat, "n_lesion_polygons", "note"]]
                                  .loc[:, lambda d: ~d.columns.duplicated()], on="image_id")
    ins = pd.DataFrame(inst_rows)
    out = mask_dir(P.derived_root, "lesion").parent
    st.to_csv(out / "mask_stats_v0.csv", index=False)
    ins.to_csv(out / "lesion_instances_v0.csv", index=False)

    # ---------------------------------------------------------------- checks
    healthy = is_normal(st)
    print(f"\nwrote {len(st)} lesion + {len(st)} cavity masks -> {out}")
    print("CHECKS")
    print("  image size (load_image) == manifest size:", int(st.img_hw_matches.sum()), "/", len(st))
    print("  PNG round-trip identical:", int(st.roundtrip_ok.sum()), "/", len(st))
    print("  n_lesions + degenerate dropped == JSON lesion polygons:",
          int((st.n_lesions + st.degenerate_dropped == st.n_lesion_polygons).sum()), "/", len(st))
    print("  degenerate lesion polygons dropped:", int(st.degenerate_dropped.sum()),
          "in", int((st.degenerate_dropped > 0).sum()), "images")
    print("  self-intersecting lesion polygons (filled as enclosed region):", int(st.self_intersecting.sum()),
          "in", int((st.self_intersecting > 0).sum()), "images")
    print("  normal with EMPTY lesion mask:", int((healthy & (st.lesion_px == 0)).sum()), "/", int(healthy.sum()))
    print("  non-normal with NON-empty lesion mask:", int((~healthy & (st.lesion_px > 0)).sum()), "/", int((~healthy).sum()))
    print("  lesion instances fully hidden by overlap:", int(st.hidden_lesions.sum()))
    print("  images with overlapping lesion polygons:", int((st.overlap_px > 0).sum()))
    print("  images with empty cavity mask:", int((st.cavity_px == 0).sum()))

    print("RASTER vs EXACT POLYGON AREA (simple polygons only, % larger)")
    print("  all lesions:", dist(ins.raster_vs_poly_pct))
    for lo, hi in [(0, 300), (300, 3000), (3000, 30000), (30000, np.inf)]:
        s = ins[(ins.poly_area >= lo) & (ins.poly_area < hi)].raster_vs_poly_pct
        print(f"  poly area {lo}-{hi} px (n={len(s)}): median {s.median():.2f}%  max {s.max():.2f}%")

    print("LESION SIZE at full resolution (per lesion, pixels)")
    print("  ", dist(ins.own_px))
    print("LESION OUTSIDE ORAL CAVITY (lesion images, % of lesion area)")
    l = st[st.lesion_px > 0]
    print("  ", dist(l.lesion_outside_cavity_pct))
    for t in (10, 25, 50, 90):
        print(f"   images with > {t}% of lesion outside cavity: {int((l.lesion_outside_cavity_pct > t).sum())}")

    flag = st[(~st.img_hw_matches) | (~st.roundtrip_ok) | (st.hidden_lesions > 0) |
              (st.degenerate_dropped > 0) | (st.self_intersecting > 0) |
              (st.cavity_px == 0) | (st.note.fillna("") != "") | (st.lesion_outside_cavity_pct > 50)]
    print(f"FLAGGED for Step 5 review: {len(flag)} images -> {out / 'flagged_v0.csv'}")
    flag[["image_id", cat, "n_lesions", "lesion_pct", "lesion_outside_cavity_pct",
          "cavity_px", "hidden_lesions", "degenerate_dropped", "self_intersecting", "note"]
         ].to_csv(out / "flagged_v0.csv", index=False)


if __name__ == "__main__":
    main()
