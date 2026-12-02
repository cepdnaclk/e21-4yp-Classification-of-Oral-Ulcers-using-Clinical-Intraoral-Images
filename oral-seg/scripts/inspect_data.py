"""Step 2: read-only inspection of the demo dataset.

Prints STRUCTURE and COUNTS only — never patient rows, metadata values or IDs.
Nothing in the raw data folder is modified.

Output: stdout + <derived_root>/reports/step02_inspect.txt (+ per-image CSV of sizes/EXIF)
Run:    .venv/bin/python scripts/inspect_data.py
"""
from __future__ import annotations

import io
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.io import EXIF_ORIENTATION_TAG, SWAPS_WH, load_image  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def h(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def dist(s: pd.Series) -> str:
    s = pd.Series(s, dtype=float)
    q = s.quantile([0, 0.05, 0.5, 0.95, 1]).round(1).tolist()
    return f"n={len(s)} min={q[0]} p5={q[1]} median={q[2]} p95={q[3]} max={q[4]}"


def polygons(seg) -> list[np.ndarray]:
    """Normalise a COCO segmentation to a list of (N, 2) arrays.
    Accepts standard [[x,y,...], ...] and the flat [x,y,...] form found in this file."""
    if isinstance(seg, dict):
        raise ValueError("RLE segmentation not supported")
    if seg and not isinstance(seg[0], (list, tuple)):
        seg = [seg]
    return [np.asarray(p, dtype=float).reshape(-1, 2) for p in seg]


def header_and_decode(fp: Path) -> dict:
    r = {"file_name": fp.name, "bytes": fp.stat().st_size}
    try:
        with Image.open(fp) as x:
            r.update(raw_w=x.width, raw_h=x.height, mode=x.mode, fmt=x.format,
                     exif=int(x.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1))
        r["ok"] = True
    except Exception as e:  # noqa: BLE001
        return {**r, "ok": False, "decode_error": type(e).__name__}
    try:
        load_image(fp)  # full pixel decode
        r["decode_error"] = ""
    except Exception as e:  # noqa: BLE001
        r["decode_error"] = f"{type(e).__name__}: {e}"
    return r


def main() -> None:
    P = load_paths()
    P.check()

    # ------------------------------------------------------------------ JSON
    h("1. ANNOTATION JSON")
    d = json.loads(P.annotations_json.read_text())
    print("top-level keys:", list(d))
    imgs = pd.DataFrame(d["images"])
    anns = pd.DataFrame(d["annotations"])
    cats = {c["id"]: c["name"] for c in d["categories"]}
    print(f"images={len(imgs)} annotations={len(anns)} categories={cats}")
    print("image entry keys:", sorted(imgs.columns), "<- no width/height in JSON")
    print("duplicate image ids:", imgs["id"].duplicated().sum(),
          "| duplicate file_names:", imgs["file_name"].duplicated().sum())
    print("annotations pointing to unknown image_id:", (~anns["image_id"].isin(imgs["id"])).sum())
    print("annotations per category:", anns["category_id"].map(cats).value_counts().to_dict())
    print("iscrowd values:", anns["iscrowd"].value_counts().to_dict())

    seg_forms = Counter(
        "rle" if isinstance(s, dict) else ("nested" if s and isinstance(s[0], (list, tuple)) else "flat")
        for s in anns["segmentation"]
    )
    print("segmentation form:", dict(seg_forms))
    polys = anns["segmentation"].map(polygons)
    anns["n_parts"] = polys.map(len)
    anns["n_pts"] = polys.map(lambda ps: min(len(p) for p in ps) if ps else 0)
    anns["max_x"] = polys.map(lambda ps: max(p[:, 0].max() for p in ps))
    anns["max_y"] = polys.map(lambda ps: max(p[:, 1].max() for p in ps))
    anns["min_xy"] = polys.map(lambda ps: min(p.min() for p in ps))
    odd = anns["segmentation"].map(lambda s: len(s) % 2 if s and not isinstance(s[0], (list, tuple)) else 0)
    print("flat polygons with odd coordinate count:", int(odd.sum()))
    print("polygon parts per annotation:", anns["n_parts"].value_counts().to_dict())
    print("annotations with <3 points (degenerate):", int((anns["n_pts"] < 3).sum()))
    print("annotations with negative coordinates:", int((anns["min_xy"] < 0).sum()))
    anns["poly_area"] = polys.map(
        lambda ps: sum(0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
                       for p in ps))
    bw_bh = anns["bbox"].map(lambda b: b[2] * b[3])
    print("JSON 'area' == polygon area:", round(float(np.isclose(anns.area, anns.poly_area, rtol=.01).mean()), 3),
          "| == bbox area:", round(float(np.isclose(anns.area, bw_bh, rtol=.01).mean()), 3),
          "-> if both ~0, the 'area' field is unreliable; use polygon area")

    per_img = anns.pivot_table(index="image_id", columns="category_id", values="id",
                               aggfunc="count", fill_value=0).rename(columns=cats)
    imgs = imgs.merge(per_img, left_on="id", right_index=True, how="left").fillna({n: 0 for n in cats.values()})
    for name in cats.values():
        imgs[name] = imgs[name].astype(int)
        print(f"{name} annotations per image:", imgs[name].value_counts().sort_index().to_dict())

    # ------------------------------------------------------------------ CSVs
    h("2. CSV FILES (headers + counts only)")
    im = pd.read_csv(P.imagewise_csv, dtype=str)
    pt = pd.read_csv(P.patientwise_csv, dtype=str)
    for name, df in (("Imagewise", im), ("Patientwise", pt)):
        print(f"{name}: shape={df.shape} columns={list(df.columns)}")
    print("Category counts:", im["Category"].value_counts().to_dict(),
          "| paper: OCA 129, OPMD 1394, Benign 748, Healthy 729")
    print("Clinical Diagnosis: distinct values =", im["Clinical Diagnosis"].nunique())
    print("Lesion Annotation Count:", im["Lesion Annotation Count"].value_counts().sort_index().to_dict())
    print("Patient ID: unique =", pt["Patient ID"].nunique(), "of", len(pt), "| paper: 714")
    stripped = [c for c in pt.columns if c != c.strip()]
    if stripped:
        print("WARNING columns with stray whitespace:", stripped)

    # ------------------------------------------------------------------ IDs agree?
    h("3. DO THE THREE SOURCES AGREE ON THE IMAGE LIST?")
    folder = {f.name for f in P.images_dir.iterdir() if f.suffix.lower() in IMG_EXT}
    json_names = set(imgs["file_name"])
    csv_stems = set(im["Image Name"])
    csv_names = {s if Path(s).suffix else s + ".jpg" for s in csv_stems}
    print(f"folder={len(folder)} json={len(json_names)} csv={len(csv_names)}")
    print("in folder not in JSON:", len(folder - json_names), "| in JSON not in folder:", len(json_names - folder))
    print("in folder not in CSV:", len(folder - csv_names), "| in CSV not in folder:", len(csv_names - folder))
    print("case/extension variants in folder:", Counter(Path(f).suffix for f in folder))

    # ------------------------------------------------------------------ patient ID
    h("4. WHERE DOES patient_id COME FROM? (hypothesis test)")
    im["stem"] = im["Image Name"].map(lambda s: Path(s).stem)
    im["patient_guess"] = im["stem"].map(lambda s: "-".join(s.split("-")[:2]))
    known = set(pt["Patient ID"])
    print("hypothesis: patient_id = first two '-' parts of image name")
    print("  images whose guessed patient is in Patientwise CSV:",
          int(im["patient_guess"].isin(known).sum()), "/", len(im))
    print("  patients in CSV with >=1 image under guess:",
          len(known & set(im["patient_guess"])), "/", len(known))
    cnt = im.groupby("patient_guess").size()
    exp = pt.set_index("Patient ID")["Image Count"].astype(int)
    both = exp.index.intersection(cnt.index)
    mism = (cnt.reindex(both) != exp.reindex(both)).sum()
    print(f"  per-patient image counts matching 'Image Count' column: {len(both) - mism}/{len(both)}")
    print("  sum of 'Image Count':", int(exp.sum()), "(should be 3000)")
    n_parts = im["stem"].map(lambda s: len(s.split("-")))
    print("  name parts per prefix:", im.assign(n=n_parts, pre=im["stem"].str[0])
          .groupby("pre")["n"].agg(lambda x: dict(Counter(x))).to_dict())
    cats_per_patient = im.groupby("patient_guess")["Category"].nunique()
    print("  patients with >1 Category across their images:", int((cats_per_patient > 1).sum()),
          "-> matters for stratified group split")
    print("  prefix x Category:\n" + pd.crosstab(im["stem"].str[0], im["Category"]).to_string())

    # ------------------------------------------------------------------ images
    h("5. IMAGES: size, EXIF orientation, readability (PRE-01)")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        rows = list(ex.map(header_and_decode, [P.images_dir / f for f in sorted(folder)], chunksize=16))
    sz = pd.DataFrame(rows)
    print("header unreadable:", int((~sz["ok"]).sum()))
    sz = sz[sz["ok"]].copy()
    bad = sz[sz["decode_error"] != ""]
    print("FULL decode failures (header-only checks miss these):", len(bad))
    for _, r in bad.iterrows():
        print(f"   {r['file_name']}: {r['decode_error']}")
    swap = sz["exif"].isin(SWAPS_WH)
    sz["up_w"] = np.where(swap, sz["raw_h"], sz["raw_w"])
    sz["up_h"] = np.where(swap, sz["raw_w"], sz["raw_h"])
    print("EXIF orientation counts:", sz["exif"].value_counts().sort_index().to_dict(),
          "(1=upright; 3=180; 6/8=90 deg, swaps W/H)")
    print("format:", sz["fmt"].value_counts().to_dict(), "| mode:", sz["mode"].value_counts().to_dict())
    print("distinct upright sizes:", sz.groupby(["up_w", "up_h"]).size().sort_values(ascending=False)
          .head(12).to_dict())
    print("orientation (upright): portrait", int((sz.up_h > sz.up_w).sum()),
          "landscape", int((sz.up_w > sz.up_h).sum()), "square", int((sz.up_w == sz.up_h).sum()))
    print("upright width :", dist(sz["up_w"]))
    print("upright height:", dist(sz["up_h"]))
    print("megapixels    :", dist(sz.up_w * sz.up_h / 1e6))
    print("file size MB  :", dist(sz["bytes"] / 1e6))

    # ------------------------------------------------------------------ polygons vs image frame
    h("6. WHICH FRAME WERE POLYGONS DRAWN IN? (raw pixels vs EXIF-upright)")
    a = anns.merge(imgs[["id", "file_name"]], left_on="image_id", right_on="id", suffixes=("", "_img"))
    a = a.merge(sz[["file_name", "raw_w", "raw_h", "up_w", "up_h", "exif"]], on="file_name")
    tol = 2
    a["fits_raw"] = (a.max_x <= a.raw_w + tol) & (a.max_y <= a.raw_h + tol)
    a["fits_up"] = (a.max_x <= a.up_w + tol) & (a.max_y <= a.up_h + tol)
    rot = a[a.exif.isin(SWAPS_WH)]
    print(f"annotations on W/H-swapping EXIF images: {len(rot)}")
    if len(rot):
        print("  fit raw frame only:", int((rot.fits_raw & ~rot.fits_up).sum()),
              "| fit upright only:", int((~rot.fits_raw & rot.fits_up).sum()),
              "| fit both (ambiguous):", int((rot.fits_raw & rot.fits_up).sum()),
              "| fit neither:", int((~rot.fits_raw & ~rot.fits_up).sum()))
    print("all annotations - outside upright frame:", int((~a.fits_up).sum()),
          "| outside raw frame:", int((~a.fits_raw).sum()))
    print("NOTE: 'fits' only rules frames OUT; Step 5 overlays are the real test.")

    h("6b. LESION SIZE (polygon area, % of image) - drives input size + min-area post-processing")
    a["pct"] = 100 * a.poly_area / (a.up_w * a.up_h)
    a["px512"] = a.poly_area * (512 / np.maximum(a.up_w, a.up_h)) ** 2  # pixels after 512 letterbox
    for cid, name in cats.items():
        t = a[a.category_id == cid]
        print(f"[{name}] % of image:", dist(t["pct"]))
        print(f"[{name}] pixels at 512 letterbox:", dist(t["px512"]))
    les = a[a.category_id == 1]
    for thr in (50, 100, 300, 1000):
        print(f"  lesions < {thr:>4} px at 512: {int((les.px512 < thr).sum())}")

    # ------------------------------------------------------------------ cross-checks
    h("7. CROSS-CHECKS: labels vs annotations")
    m = im.assign(file_name=im["stem"] + ".jpg").merge(imgs, on="file_name", how="left")
    L, C = "Lesion", "Oral Cavity"
    print("lesion count: JSON vs CSV 'Lesion Annotation Count' agree:",
          int((m[L] == m["Lesion Annotation Count"].astype(int)).sum()), "/", len(m))
    bad = m[m[L] != m["Lesion Annotation Count"].astype(int)]
    for _, r in bad.iterrows():
        print(f"  mismatch: Category={r['Category']} csv={r['Lesion Annotation Count']} json={r[L]}")
    print("images with !=1 oral cavity polygon (by Category):",
          m[m[C] != 1].groupby(["Category", C]).size().to_dict())
    print("images by Category x (has lesion polygon):\n" +
          pd.crosstab(m["Category"], m[L] > 0).to_string())
    print("images by Category x (has oral cavity polygon):\n" +
          pd.crosstab(m["Category"], m[C] > 0).to_string())
    print("images with NO annotation at all:", int(((m[L] == 0) & (m[C] == 0)).sum()))
    print("Healthy images WITH lesion polygons (suspicious):",
          int(((m["Category"] == "Healthy") & (m[L] > 0)).sum()))
    print("non-Healthy images with NO lesion polygon (unannotated != healthy):",
          int(((m["Category"] != "Healthy") & (m[L] == 0)).sum()))

    out = P.derived_root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    sz.drop(columns=["ok"]).to_csv(out / "step02_image_sizes.csv", index=False)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text)
    P = load_paths()
    (P.derived_root / "reports").mkdir(parents=True, exist_ok=True)
    (P.derived_root / "reports" / "step02_inspect.txt").write_text(text)
    print(f"\nsaved -> {P.derived_root / 'reports'}")
