"""Pre-letterbox every included image ONCE into a single uint8 array.

Why: decoding 1280-pixel phone photos every epoch is the slowest part of training.
Doing it once makes each epoch several times faster. Same preprocessing as
extract_features.py (EXIF-upright, letterbox, pad 0, bicubic), no augmentation.

Output: <derived_root>/cls/cache/letterbox_<size>.npy  (+ _ids.csv)
Size at 224: about 450 MB on disk.
Usage: python scripts/cache_images.py --size 224
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from oralcls.data import cache_paths, letterbox, load_table
from oralseg.io import load_image
from oralseg.paths import load_paths


def _one(args):
    path, size = args
    return letterbox(load_image(path), size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    P = load_paths()
    t = load_table(P)
    f, idf = cache_paths(P, a.size)
    if f.exists():
        raise SystemExit(f"{f} already exists; delete it to rebuild.")
    f.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(len(t), a.size, a.size, 3))
    jobs = [(P.images_dir / p, a.size) for p in t["orig_path"]]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, img in enumerate(ex.map(_one, jobs, chunksize=16)):
            arr[i] = img
            if i % 500 == 0:
                print(f"  {i}/{len(t)}", flush=True)
    arr.flush()
    pd.DataFrame({"image_id": t["image_id"], "row": np.arange(len(t))}).to_csv(idf, index=False)
    print(f"cached {arr.shape} -> {f}  ({f.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
