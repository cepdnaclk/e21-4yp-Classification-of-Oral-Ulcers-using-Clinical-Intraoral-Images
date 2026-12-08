"""Step 7: one-off training cache — every included image + masks shrunk to longest side 1024.

Reads:  manifest_v0.csv, originals (via load_image: EXIF applied, RGB), masks_v0/{lesion,cavity}
Writes: <derived_root>/cache_1024_v0/img/<id>.jpg      JPEG q95 (originals are JPEG already)
        <derived_root>/cache_1024_v0/{lesion,cavity}/<id>.png   lossless, NEAREST-resized
        <derived_root>/cache_1024_v0/cache_meta_v0.csv  original vs cache size, scale
Run:    .venv/bin/python scripts/build_cache.py [--workers N] [--overwrite]
Originals are never modified; delete the cache folder and re-run to rebuild it.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.data import CACHE_SIZE, INPUT_SIZE, MASK_KINDS, cache_paths, cache_root, letterbox, shrink  # noqa: E402
from oralseg.io import load_image  # noqa: E402
from oralseg.manifest import is_normal  # noqa: E402
from oralseg.masks import load_mask, mask_path  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402

import albumentations as A  # noqa: E402

P = load_paths()
ROOT = cache_root(P.derived_root)
LB = A.Compose(letterbox(INPUT_SIZE))


def process(job: dict) -> dict:
    iid, overwrite = job["image_id"], job["overwrite"]
    out = cache_paths(ROOT, iid)
    if overwrite or not all(p.exists() for p in out.values()):
        img = load_image(P.images_dir / job["orig_path"])
        masks = {k: load_mask(mask_path(P.derived_root, k, iid)) for k in MASK_KINDS}
        small, sm = shrink(img, masks, CACHE_SIZE)
        for p in out.values():
            p.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(out["image"]), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        for k in MASK_KINDS:
            ok &= cv2.imwrite(str(out[k]), sm[k], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise IOError(f"failed to write cache for {iid}")
        full_px = {k: int((m > 0).sum()) for k, m in masks.items()}
    else:
        full_px = {k: int((load_mask(mask_path(P.derived_root, k, iid)) > 0).sum()) for k in MASK_KINDS}
        sm = {k: cv2.imread(str(out[k]), cv2.IMREAD_UNCHANGED) for k in MASK_KINDS}
    les = sm["lesion"]
    lb = LB(image=np.zeros((*les.shape, 3), np.uint8), mask=(les > 0).astype(np.uint8))["mask"]
    return {"image_id": iid, "orig_w": job["width"], "orig_h": job["height"],
            "cache_w": les.shape[1], "cache_h": les.shape[0], "scale": les.shape[1] / job["width"],
            "lesion_px_full": full_px["lesion"], "lesion_px_cache": int((les > 0).sum()),
            "lesion_px_512": int(lb.sum()), "cavity_px_full": full_px["cavity"],
            "cavity_px_cache": int((sm["cavity"] > 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    man = pd.read_csv(P.derived_root / "manifest" / "manifest_v0.csv", dtype={"image_id": str}, keep_default_na=False)
    man = man[man["include"].astype(str) == "True"]
    jobs = [dict(image_id=r.image_id, orig_path=r.orig_path, width=int(r.width), height=int(r.height),
                 overwrite=args.overwrite) for r in man.itertuples()]
    print(f"caching {len(jobs)} images -> {ROOT}")
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(process, jobs, chunksize=8), 1):
            rows.append(r)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}")
    meta = pd.DataFrame(rows).merge(man[["image_id", "level1_label"]], on="image_id")
    meta.to_csv(ROOT / "cache_meta_v0.csv", index=False)

    les = ~is_normal(meta)
    print("CHECKS")
    print(f"  cached: {len(meta)} / {len(jobs)}")
    print(f"  longest side == {CACHE_SIZE}: {(meta[['cache_w', 'cache_h']].max(axis=1) == CACHE_SIZE).sum()} / {len(meta)}")
    print(f"  aspect ratio kept (<1%): {((meta.cache_w / meta.cache_h) / (meta.orig_w / meta.orig_h) - 1).abs().lt(0.01).sum()} / {len(meta)}")
    print(f"  normal with empty lesion mask: {(meta.loc[~les, 'lesion_px_cache'] == 0).sum()} / {(~les).sum()}")
    print(f"  lesion images still non-empty at 1024: {(meta.loc[les, 'lesion_px_cache'] > 0).sum()} / {les.sum()}")
    print(f"  lesion images still non-empty at 512:  {(meta.loc[les, 'lesion_px_512'] > 0).sum()} / {les.sum()}")
    ratio = meta.loc[les, "lesion_px_cache"] / (meta.loc[les, "lesion_px_full"] * meta.loc[les, "scale"] ** 2)
    print(f"  lesion area kept at 1024 (vs expected): median {ratio.median():.3f}  min {ratio.min():.3f}  max {ratio.max():.3f}")
    q = meta.loc[les, "lesion_px_512"].quantile([0, .05, .5])
    print(f"  lesion px per image at 512: min {q[0]:.0f}  p5 {q[.05]:.0f}  median {q[.5]:.0f}")
    size = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
    print(f"\ncache size on disk: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
