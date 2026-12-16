"""Step 10: lesion crops for the classification members, from PREDICTED masks.

Per image: predict -> original resolution -> threshold 0.5 -> clean (fill holes, remove
regions < min area from TRAINING lesion sizes) -> one crop per remaining region, largest
first (box + margin, square, cut from the ORIGINAL photo, resized). No region left -> the
whole photo, letterboxed, fallback = 1.
--crop-mode pad   (default) square centred on the lesion, black where it leaves the photo
--crop-mode shift square capped at the photo's short side and slid inside the photo (real
                  tissue instead of black). Both kept until the classifier compares them;
                  pad_pct column = % of each crop that is black.

Reads:  <run>/config.json + best.pt, manifest, split, cache, ORIGINAL photos
Writes: <derived_root>/crops_v0/<run name>/m<margin%>_s<size>_<mode>/<split>/<image_id>_c<k>.jpg
        .../crops_<split>.csv     handover table (one row per crop)
        .../gallery_<split>.html  local picture check (LOCAL ONLY: patient images)
Run:    .venv/bin/python scripts/make_crops.py --run <run_dir> [--split val] [--margin 0.15] [--size 512] [--crop-mode pad|shift]

Crops come from PREDICTED masks, never reference masks (CLAUDE.md §5): reference-mask crops
would score a perfect segmenter that does not exist in real use.
Open group decisions (CLAUDE.md §10 items 7, 8; SEG-07): multi-lesion policy (here: one crop
per region, all listed with a rank), crop size and margin (CLI options).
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
from oralseg.evaluate import predict_threshold, to_original  # noqa: E402
from oralseg.infer import letterbox_boxes, load_run, pick_device, predict, split_table, training_lesion_sizes  # noqa: E402
from oralseg.io import load_image  # noqa: E402
from oralseg.postprocess import (CROP_MODES, clean, crop_box, crop_square, letterbox_image,  # noqa: E402
                                 min_area_from_training, pad_fraction, regions, resize_square)
from oralseg.paths import load_paths  # noqa: E402

P = load_paths()


def crop_job(job: dict) -> list[dict]:
    iid = job["image_id"]
    img = load_image(P.images_dir / job["orig_path"])
    H, W = img.shape[:2]
    assert (H, W) == (job["h"], job["w"]), f"{iid}: image {(H, W)} != manifest {(job['h'], job['w'])}"
    prob = to_original(job["prob"].astype(np.float32), job["box"], H, W)
    mask = clean(predict_threshold(prob), job["min_area_pct"])
    regs = regions(mask, prob)
    if job["max_crops"]:
        regs = regs[:job["max_crops"]]
    out_dir = Path(job["out_dir"])
    rows = []
    if not regs:  # fallback: whole photo
        crop = letterbox_image(img, job["size"])
        name = f"{iid}_full.jpg"
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return [{"image_id": iid, "crop_path": name, "component_rank": 0, "n_regions": 0, "fallback": 1,
                 "x": 0, "y": 0, "w": W, "h": H, "crop_x0": 0, "crop_y0": 0, "crop_side": max(H, W),
                 "pad_pct": 100 * (1 - min(H, W) / max(H, W)), "area_pct": 0.0, "mean_prob": float("nan")}]
    for k, r in enumerate(regs, 1):
        x0, y0, side = crop_box(r["x"], r["y"], r["w"], r["h"], job["margin"], W, H, job["mode"])
        crop = resize_square(crop_square(img, x0, y0, side), job["size"])
        name = f"{iid}_c{k}.jpg"
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"image_id": iid, "crop_path": name, "component_rank": k, "n_regions": len(regs), "fallback": 0,
                     "x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"], "crop_x0": x0, "crop_y0": y0,
                     "crop_side": side, "pad_pct": 100 * pad_fraction(x0, y0, side, W, H), "area_pct": r["area_pct"], "mean_prob": r["mean_prob"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--margin", type=float, default=0.15, help="context on each side, fraction of box (SEG-07: 0/0.15/0.3)")
    ap.add_argument("--size", type=int, default=512, help="crop side in pixels (classification member decides)")
    ap.add_argument("--crop-mode", default="pad", choices=CROP_MODES,
                    help="pad: centred, black outside the photo; shift: slid inside the photo (see docstring)")
    ap.add_argument("--max-crops", type=int, default=0, help="max crops per image, largest first (0 = all)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gallery", type=int, default=60, help="crops shown per gallery section")
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test:
        sys.exit("Refusing TEST without --confirm-test (final end-to-end evaluation only, CLAUDE.md §5).")
    if a.split == "train":
        print("NOTE: train-split crops come from a model that SAW these images, so they are cleaner than "
              "real-use crops. Whether the classifier trains on these or on reference crops is a group decision.")

    dev = pick_device(a.device)
    tab = split_table(P.derived_root, a.split)
    model, ck, cfg = load_run(a.run, a.ckpt, dev)
    probs = predict(model, tab, P.derived_root, dev, a.batch)
    min_area = min_area_from_training(training_lesion_sizes(P.derived_root)[1])
    print(f"predicted {len(probs)} images ({a.split}); min region {min_area:.4f}% of image; "
          f"margin {a.margin:.0%}; size {a.size}; crop mode {a.crop_mode}")

    root = P.derived_root / "crops_v0" / a.run.name / f"m{round(a.margin * 100)}_s{a.size}_{a.crop_mode}"
    out_dir = root / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes = letterbox_boxes(tab)
    jobs = [{"image_id": r.image_id, "orig_path": r.orig_path, "h": int(r.height), "w": int(r.width),
             "prob": probs[r.image_id], "box": boxes[(r.cache_h, r.cache_w)], "min_area_pct": min_area,
             "margin": a.margin, "size": a.size, "max_crops": a.max_crops, "mode": a.crop_mode, "out_dir": str(out_dir)}
            for r in tab.itertuples()]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(crop_job, jobs, chunksize=2):
            rows += r
    df = pd.DataFrame(rows).merge(tab[["image_id", "patient_id", "split"]], on="image_id")
    df.insert(1, "split", df.pop("split"))
    df.insert(2, "patient_id", df.pop("patient_id"))
    df["margin"], df["crop_size"], df["crop_mode"] = a.margin, a.size, a.crop_mode
    df["run"], df["ckpt"], df["min_area_pct"] = a.run.name, a.ckpt, min_area
    df.to_csv(root / f"crops_{a.split}.csv", index=False)

    # ---------------------------------------------------------------- summary
    per_img = df.groupby("image_id").agg(fb=("fallback", "max"), n=("n_regions", "max"))
    normal = set(tab.loc[tab.level1_label == "normal", "image_id"])
    is_n = per_img.index.isin(normal)
    print(f"\nCROPS ({a.split}): {len(df)} files from {len(per_img)} images -> {root}")
    print(f"  lesion images: {(~is_n).sum()} | with >=1 crop {int(((per_img.fb == 0) & ~is_n).sum())} | "
          f"fallback (nothing found) {int(((per_img.fb == 1) & ~is_n).sum())}")
    print(f"  normal images: {is_n.sum()} | fallback (correctly empty) {int(((per_img.fb == 1) & is_n).sum())} | "
          f"with false crops {int(((per_img.fb == 0) & is_n).sum())}")
    reg = df[df.fallback == 0]
    print(f"  black padding (region crops): any {int((reg.pad_pct > 0).sum())} of {len(reg)} | "
          f">10% {int((reg.pad_pct > 10).sum())} | >25% {int((reg.pad_pct > 25).sum())}")
    print(f"  crops per image (when >=1): " + str(per_img.loc[per_img.fb == 0, "n"].value_counts().sort_index().to_dict()))

    # ---------------------------------------------------------------- local gallery
    rng = np.random.default_rng(0)
    def sample(d, k): return d.iloc[rng.permutation(len(d))[:k]] if len(d) else d  # noqa: E704
    lesion_ids = set(tab.image_id) - normal
    secs = [("Crops from lesion images (random)", sample(df[df.image_id.isin(lesion_ids) & (df.fallback == 0)], a.gallery)),
            ("Images with several crops (all crops shown)",
             df[df.image_id.isin(sample(per_img[per_img.n > 1].reset_index(), 8).image_id if (per_img.n > 1).any() else [])]),
            ("False crops on normal images (random)", sample(df[df.image_id.isin(normal) & (df.fallback == 0)], a.gallery // 2)),
            ("Fallback: lesion images where nothing was found", df[df.image_id.isin(lesion_ids) & (df.fallback == 1)])]
    parts = ["<!doctype html><meta charset=utf-8><title>Crops (LOCAL ONLY)</title><style>"
             "body{font-family:system-ui;margin:16px;background:#111;color:#eee}"
             ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px}"
             "figure{margin:0}img{width:100%;border:1px solid #333}figcaption{font-size:12px;color:#aaa}</style>",
             f"<h1>Crops &middot; {html.escape(a.run.name)} &middot; {a.split} &middot; margin {a.margin:.0%} &middot; "
             f"{a.size}px &middot; mode {a.crop_mode}</h1><p>From PREDICTED masks. Patient images: keep on this computer, never upload.</p>"]
    for title, d in secs:
        parts.append(f"<h2>{html.escape(title)} ({len(d)})</h2><div class=g>")
        for r in d.itertuples():
            cap = (f"{r.image_id} #{r.component_rank} &middot; {r.area_pct:.2f}% &middot; p={r.mean_prob:.2f}"
                   + (f" &middot; black {r.pad_pct:.0f}%" if r.pad_pct > 0 else "")
                   if not r.fallback else f"{r.image_id} &middot; full image (fallback)")
            parts.append(f'<figure><img loading=lazy src="{a.split}/{html.escape(r.crop_path)}"><figcaption>{cap}'
                         "</figcaption></figure>")
        parts.append("</div>")
    (root / f"gallery_{a.split}.html").write_text("\n".join(parts))
    print(f"  gallery: open {root / f'gallery_{a.split}.html'}")


if __name__ == "__main__":
    main()
