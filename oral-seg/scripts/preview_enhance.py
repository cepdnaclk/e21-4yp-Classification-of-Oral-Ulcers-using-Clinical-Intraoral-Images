"""PRE-02..04 previews: side-by-side enhancement panels. For LOOKING only; selects nothing.

Writes: <derived_root>/previews/enhance/<flag>_<image_id>.jpg   top: whole photo, bottom: centre zoom
        <derived_root>/previews/enhance/measures.csv            all sampled images x methods
Images are shrunk to 1024 px first (the training cache size), then enhanced. Patient images: keep local.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.enhance import METHODS, measure  # noqa: E402
from oralseg.io import load_image  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402

SEED, SIZE, TILE = 42, 1024, 400
N_MEASURE, N_PANEL = 8, 3  # per quality flag


def tile(img: np.ndarray, text: str = "") -> np.ndarray:
    s = TILE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    out = np.zeros((TILE, TILE, 3), np.uint8)
    out[:img.shape[0], :img.shape[1]] = img
    if text:
        cv2.rectangle(out, (0, TILE - 34), (TILE, TILE), (0, 0, 0), -1)
        cv2.putText(out, text, (8, TILE - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    cv2.setNumThreads(4)
    P = load_paths()
    P.check(need_annotations=False)
    man = pd.read_csv(P.derived_root / "manifest" / "manifest_v0.csv", dtype={"image_id": str}, keep_default_na=False)
    # one image per patient, then the same number from each quality flag
    pick = man.sample(frac=1, random_state=SEED).drop_duplicates("patient_id").groupby("quality_flag").head(N_MEASURE)
    out = P.derived_root / "previews" / "enhance"
    out.mkdir(parents=True, exist_ok=True)

    def load(name: str) -> np.ndarray:
        img = load_image(P.images_dir / name)
        s = min(1.0, SIZE / max(img.shape[:2]))
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img

    with ThreadPoolExecutor(8) as ex:
        images = list(ex.map(load, pick["orig_path"]))

    rows, seen = [], {}
    for (_, r), img in zip(pick.iterrows(), images):
        res = {n: f(img) for n, f in METHODS.items()}
        rows += [{"image_id": r.image_id, "flag": r.quality_flag, "method": n, **measure(x, img)} for n, x in res.items()]
        seen[r.quality_flag] = seen.get(r.quality_flag, 0) + 1
        if seen[r.quality_flag] <= N_PANEL:
            h, w = img.shape[:2]
            c = min(200, h, w)
            y, x0 = (h - c) // 2, (w - c) // 2
            top = np.hstack([tile(x, n) for n, x in res.items()])
            zoom = np.hstack([tile(x[y:y + c, x0:x0 + c]) for x in res.values()])
            cv2.imwrite(str(out / f"{r.quality_flag}_{r.image_id}.jpg"),
                        cv2.cvtColor(np.vstack([top, zoom]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    d = pd.DataFrame(rows)
    d.to_csv(out / "measures.csv", index=False)

    cols = ["sharpness", "noise", "lightness", "colour_change"]
    o = d[d.method == "original"].set_index("image_id")
    for c in ("sharpness", "noise"):
        d[c] = d[c] / d["image_id"].map(o[c])
    order = list(METHODS)
    print(f"{len(pick)} images, one per patient: {pick.quality_flag.value_counts().to_dict()}")
    print("\nMedian per method (sharpness and noise: 1.00 = same as original)")
    print(d.groupby("method")[cols].median().loc[order].round(2).to_string())
    print("\nMedian lightness by flag (0-100)")
    print(d.pivot_table(index="flag", columns="method", values="lightness", aggfunc="median")[["original", "clahe", "gamma"]].round(0).to_string())
    print("\nMedian ORIGINAL sharpness by flag")
    print(o.groupby("flag")["sharpness"].median().round(1).to_string())
    print(f"\npanels in {out}")


if __name__ == "__main__":
    main()
