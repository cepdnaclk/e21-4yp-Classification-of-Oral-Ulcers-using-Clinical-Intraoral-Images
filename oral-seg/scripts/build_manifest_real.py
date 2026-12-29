"""R5: build the manifest for the REAL dataset (group release v1.0, CLAUDE.md §2a).

Maps the release's images.csv onto the project schema (CLAUDE.md §7). Read-only on the release.
Output: <derived_root>/manifest/manifest_v0.csv  (outside the repo, never committed)
Run:    python scripts/build_manifest_real.py     (rerun when labels or annotations arrive)

Mapping decisions:
  image_id, patient_id  as in the release (image_id = first 8 hex chars of the original's SHA-256)
  orig_path             <image_id>.jpg, relative to raw.images_dir
  level1/level2_label   NA for every image: diagnoses are not mapped or clinician-approved yet
                        (R6). Never derive them here from the free-text diagnosis.
  label_source          not_reported, because there is no label yet
  device, capture_date  NA: the release removed EXIF. Use `batch` for confounding checks
  visit_id, duplicate_group  NA: not provided by the release
  quality_flag          first match of QUALITY_PRIORITY; the full value stays in source_quality_flags
  annotation_status     none
  include               False / "awaiting_annotation" for every image: unannotated is NOT healthy,
                        so nothing can reach segmentation training by accident
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.io import EXIF_ORIENTATION_TAG  # noqa: E402
from oralseg.manifest import SCHEMA_COLUMNS, validate  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402

DATASET = "real_ulcer_v1"
EXPECTED = {"images": 5733, "patients": 1299, "batches": 27}  # frozen release v1.0
QUALITY_PRIORITY = ["blur", "dark", "bright", "low_res"]

# Release columns kept under a source_ name: recorded text, not our labels.
SOURCE_COLUMNS = {
    "diagnosis": "source_diagnosis",
    "histopath_diagnosis": "source_histopath_diagnosis",
    "image_category": "source_category",
    "quality_flags": "source_quality_flags",
    "metadata_inherited": "source_metadata_inherited",
}


def map_quality(flags: str) -> str:
    parts = set(filter(None, flags.split("+")))
    unknown = parts - set(QUALITY_PRIORITY)
    assert not unknown, f"unknown quality flags: {sorted(unknown)}"
    return next((q for q in QUALITY_PRIORITY if q in parts), "ok")


def to_manifest(rel: pd.DataFrame) -> pd.DataFrame:
    """images.csv (all columns read as str, blanks as "") -> manifest rows."""
    m = pd.DataFrame({
        "image_id": rel["image_id"],
        "patient_id": rel["patient_id"],
        "visit_id": "NA",
        "orig_path": rel["image_id"] + ".jpg",
        "level1_label": "NA",
        "level2_label": "NA",
        "label_source": "not_reported",
        "width": rel["width"].astype(int),
        "height": rel["height"].astype(int),
        "device": "NA",
        "capture_date": "NA",
        "quality_flag": rel["quality_flags"].map(map_quality),
        "duplicate_group": "NA",
        "annotation_status": "none",
        "include": False,
        "exclude_reason": "awaiting_annotation",
        "split": "",
        "batch": rel["batch"],
    })
    for src, dst in SOURCE_COLUMNS.items():
        m[dst] = rel[src]
    extra = [c for c in m.columns if c not in SCHEMA_COLUMNS]
    return m[SCHEMA_COLUMNS + extra].sort_values(["patient_id", "image_id"]).reset_index(drop=True)


def read_header(fp: Path) -> tuple[int, int, int]:
    with Image.open(fp) as im:  # header only; build_cache.py does the full decode
        return im.width, im.height, int(im.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)


def check_files(m: pd.DataFrame, images_dir: Path, n_open: int | None) -> int:
    """All file names are compared; n_open random files (None = all) are opened to check their size."""
    on_disk = {f.name for f in images_dir.iterdir()}
    assert on_disk == set(m["orig_path"]), f"files and images.csv differ: {len(on_disk ^ set(m['orig_path']))} names"
    m = m if n_open is None else m.sample(min(n_open, len(m)), random_state=42)
    with ThreadPoolExecutor(16) as ex:  # threads: the time goes on waiting for the disk
        got = list(ex.map(read_header, [images_dir / p for p in m["orig_path"]]))
    want = list(zip(m["width"], m["height"], [1] * len(m)))
    bad = [p for p, g, w in zip(m["orig_path"], got, want) if g != w]
    assert not bad, f"{len(bad)} files differ from images.csv in size or are not upright, e.g. {bad[:3]}"
    return len(m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-all", action="store_true",
                    help="open every image, not a random 100 (about 30 min when /new-home is busy)")
    args = ap.parse_args()

    P = load_paths()
    assert P.dataset == DATASET, f"paths.yaml dataset is {P.dataset!r}; this adapter is for {DATASET!r}"
    P.check(need_annotations=False)
    if P.annotations_json is not None:
        sys.exit("annotations_json is set, but this adapter does not read annotations yet (R8).")

    rel = pd.read_csv(P.imagewise_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m = to_manifest(rel)
    got = {"images": len(m), "patients": m["patient_id"].nunique(), "batches": m["batch"].nunique()}
    assert got == EXPECTED, f"not release v1.0: {got} != {EXPECTED}"

    pt = pd.read_csv(P.patientwise_csv, dtype=str, encoding="utf-8-sig").set_index("patient_id")["n_images"].astype(int)
    n = m.groupby("patient_id").size()
    assert set(n.index) == set(pt.index) and (n.reindex(pt.index) == pt).all(), "image counts differ from patients.csv"

    validate(m)
    opened = check_files(m, P.images_dir, None if args.check_all else 100)

    out = P.derived_root / "manifest" / "manifest_v0.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out, index=False)

    print(f"files: all {len(m)} names match images.csv; opened {opened}, sizes match and upright")
    print(f"wrote {out}  rows={len(m)} cols={len(m.columns)}")
    print(f"{got}  images/patient: min={n.min()} median={int(n.median())} max={n.max()}")
    print("include:", m["include"].value_counts().to_dict(), m["exclude_reason"].value_counts().to_dict())
    print("level1_label:", m["level1_label"].value_counts().to_dict())
    print("quality_flag:", m["quality_flag"].value_counts().to_dict())
    print("patients in more than one batch:", int((m.groupby("patient_id")["batch"].nunique() > 1).sum()))


if __name__ == "__main__":
    main()
