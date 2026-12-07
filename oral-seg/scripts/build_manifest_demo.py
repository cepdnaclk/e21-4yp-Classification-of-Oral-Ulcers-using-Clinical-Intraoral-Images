"""Step 3: build manifest_v0.csv for the DEMO dataset (Piyarathne et al. 2024).

Maps the demo's own fields onto the project schema (CLAUDE.md §7). Read-only on raw data.
Output: <derived_root>/manifest/manifest_v0.csv  (git-ignored location, outside the repo)

Mapping decisions (demo only — see the printed summary):
  image_id          file stem, e.g. "R-12-3"
  patient_id        first two '-' parts ("R-12"); verified in Step 2 (714/714 counts match)
  visit_id          NA — not provided by the dataset
  orig_path         relative to raw.images_dir, so the manifest is machine-independent
  level1_label      "normal" for Healthy; NA for OCA/OPMD/Benign — these are NOT our
                    ulcer classes and must not be mapped onto ulcer / non_ulcer_lesion
  level2_label      NA
  label_source      "histopathology" for OCA (paper: 100% confirmed); otherwise
                    "not_reported" (paper gives only class-level percentages)
  width, height     EXIF-upright pixel size (the frame the polygons are drawn in)
  device            EXIF Make + Model; NA if absent
  capture_date      EXIF DateTimeOriginal (date only); NA if absent
  quality_flag      "unchecked" — the authors filtered blur, but we have not checked
  duplicate_group   NA — not computed yet (patient-level split already keeps bursts together)
  annotation_status "external" — polygons from the dataset authors, not reviewed by us
  include           eligibility rules written BEFORE training (see ELIGIBILITY below)
  split             empty — set in Step 6

Extra demo columns (kept, not in schema): source_category, source_diagnosis,
json_image_id (to join annotations), n_lesion_polygons, n_cavity_polygons,
exif_orientation, note.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.io import EXIF_ORIENTATION_TAG, SWAPS_WH, load_image  # noqa: E402
from oralseg.manifest import SCHEMA_COLUMNS, validate  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402

LESION, CAVITY = 1, 2
EXIF_IFD, DATETIME_ORIGINAL, MAKE, MODEL = 0x8769, 36867, 271, 272

# Eligibility for LESION segmentation (variant B), fixed before any training.
ELIGIBILITY = """
  exclude if: image file unreadable (full decode fails, incl. truncated JPEG)
  exclude if: Category != Healthy and no lesion polygon   (unannotated != healthy)
  exclude if: Category == Healthy and has lesion polygon  (label/annotation conflict)
  keep, with note: JSON vs CSV lesion count disagree (JSON geometry is what is used)
  keep, with note: oral cavity polygon count != 1 (only matters for variants A/C)
  exclude if: listed in REJECTED_ANNOTATIONS (Step 5 visual review, decided before training)
"""

# Step 5 review (2026-12-07), decided BEFORE any training. Never add to this list after
# seeing model results. image_id -> reason.
REJECTED_ANNOTATIONS = {
    # No cavity polygon, CSV 2 lesions vs JSON 3, one "lesion" = 57% of image and almost
    # entirely outside the mouth: whole-mouth outline mislabelled as Lesion.
    "N-226-01": "annotation_rejected_cavity_labelled_as_lesion",
}


def patient_from_stem(stem: str) -> str:
    return "-".join(stem.split("-")[:2])


def exif_fields(fp: Path) -> dict:
    with Image.open(fp) as im:
        ex = im.getexif()
        orient = int(ex.get(EXIF_ORIENTATION_TAG, 1) or 1)
        w, h = (im.height, im.width) if orient in SWAPS_WH else (im.width, im.height)
        make = str(ex.get(MAKE, "") or "").strip("\x00 ")
        model = str(ex.get(MODEL, "") or "").strip("\x00 ")
        dto = str(ex.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL, "") or "").strip("\x00 ")
    device = " ".join(x for x in (make, model) if x) or "NA"
    date = dto[:10].replace(":", "-") if len(dto) >= 10 else "NA"
    return dict(width=w, height=h, exif_orientation=orient, device=device, capture_date=date)


def read_one(fp: Path) -> dict:
    """EXIF fields + a FULL decode. Header-only checks (PIL verify) miss truncated JPEGs."""
    try:
        r = {"file_name": fp.name, **exif_fields(fp)}
    except Exception as e:  # noqa: BLE001
        return {"file_name": fp.name, "readable": False, "read_error": type(e).__name__,
                "width": 0, "height": 0, "exif_orientation": 0, "device": "NA", "capture_date": "NA"}
    try:
        h, w = load_image(fp).shape[:2]
        assert (h, w) == (r["height"], r["width"]), "decoded size != EXIF-upright size"
        r.update(readable=True, read_error="")
    except Exception as e:  # noqa: BLE001
        msg = "truncated" if "truncated" in str(e) else type(e).__name__
        r.update(readable=False, read_error=msg)
    return r


def main() -> None:
    P = load_paths()
    P.check()

    d = json.loads(P.annotations_json.read_text())
    ann = pd.DataFrame(d["annotations"])
    counts = ann.pivot_table(index="image_id", columns="category_id", values="id",
                             aggfunc="count", fill_value=0)
    jimg = pd.DataFrame(d["images"]).rename(columns={"id": "json_image_id"})
    jimg["n_lesion_polygons"] = jimg["json_image_id"].map(counts.get(LESION, {})).fillna(0).astype(int)
    jimg["n_cavity_polygons"] = jimg["json_image_id"].map(counts.get(CAVITY, {})).fillna(0).astype(int)

    im = pd.read_csv(P.imagewise_csv, dtype=str)
    im["file_name"] = im["Image Name"].map(lambda s: s if Path(s).suffix else s + ".jpg")
    df = im.merge(jimg, on="file_name", how="outer", validate="one_to_one", indicator=True)
    assert (df["_merge"] == "both").all(), "CSV and JSON image lists differ — rerun Step 2"

    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        rows = list(ex.map(read_one, [P.images_dir / fn for fn in df["file_name"]], chunksize=16))
    df = df.merge(pd.DataFrame(rows), on="file_name", validate="one_to_one")

    m = pd.DataFrame({
        "image_id": df["file_name"].map(lambda s: Path(s).stem),
        "orig_path": df["file_name"],
        "source_category": df["Category"],
        "source_diagnosis": df["Clinical Diagnosis"],
        "json_image_id": df["json_image_id"].astype(int),
        "n_lesion_polygons": df["n_lesion_polygons"],
        "n_cavity_polygons": df["n_cavity_polygons"],
        "exif_orientation": df["exif_orientation"],
        "width": df["width"], "height": df["height"],
        "device": df["device"], "capture_date": df["capture_date"],
    })
    m["patient_id"] = m["image_id"].map(patient_from_stem)
    m["visit_id"] = "NA"
    m["level1_label"] = m["source_category"].map(lambda c: "normal" if c == "Healthy" else "NA")
    m["level2_label"] = "NA"
    m["label_source"] = m["source_category"].map(lambda c: "histopathology" if c == "OCA" else "not_reported")
    m["quality_flag"] = "unchecked"
    m["duplicate_group"] = "NA"
    m["annotation_status"] = "external"
    m["split"] = ""

    # ---- eligibility
    healthy = m["source_category"] == "Healthy"
    has_les = m["n_lesion_polygons"] > 0
    reason = pd.Series("", index=m.index)
    reason[~df["readable"].values] = "unreadable_" + df.loc[~df["readable"], "read_error"].values
    reason[(reason == "") & ~healthy & ~has_les] = "lesion_class_without_lesion_polygon"
    reason[(reason == "") & healthy & has_les] = "healthy_with_lesion_polygon"
    rej = m["image_id"].isin(REJECTED_ANNOTATIONS)
    assert rej.sum() == len(REJECTED_ANNOTATIONS), "REJECTED_ANNOTATIONS id not in dataset"
    reason[(reason == "") & rej] = m.loc[(reason == "") & rej, "image_id"].map(REJECTED_ANNOTATIONS)
    m.loc[rej, "annotation_status"] = "rejected"
    m["exclude_reason"] = reason
    m["include"] = reason == ""

    notes = []
    csv_n = df["Lesion Annotation Count"].astype(int).values
    for i in range(len(m)):
        n = []
        if csv_n[i] != m.at[i, "n_lesion_polygons"]:
            n.append(f"lesion_count_csv{csv_n[i]}_json{m.at[i, 'n_lesion_polygons']}")
        if m.at[i, "n_cavity_polygons"] != 1:
            n.append(f"cavity_polygons_{m.at[i, 'n_cavity_polygons']}")
        notes.append(";".join(n))
    m["note"] = notes

    # ---- cross-check against Patientwise_Data.csv
    pt = pd.read_csv(P.patientwise_csv, dtype=str).set_index("Patient ID")["Image Count"].astype(int)
    got = m.groupby("patient_id").size()
    assert set(got.index) == set(pt.index), "patient_id set differs from Patientwise_Data.csv"
    assert (got.reindex(pt.index) == pt).all(), "per-patient image counts differ from Patientwise_Data.csv"

    extra = [c for c in m.columns if c not in SCHEMA_COLUMNS]
    m = m[SCHEMA_COLUMNS + extra].sort_values(["patient_id", "image_id"]).reset_index(drop=True)
    validate(m, images_dir=P.images_dir)

    out = P.derived_root / "manifest" / "manifest_v0.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out, index=False)

    # ---- summary (counts only)
    print(f"wrote {out}  rows={len(m)} cols={len(m.columns)}")
    print(f"patients={m.patient_id.nunique()}  images/patient: "
          f"min={got.min()} median={int(got.median())} max={got.max()}")
    print("include:", m["include"].value_counts().to_dict())
    print("exclude_reason:", m.loc[~m.include, "exclude_reason"].value_counts().to_dict() or "none")
    print("source_category:", m["source_category"].value_counts().to_dict())
    print("level1_label:", m["level1_label"].value_counts().to_dict())
    print("label_source:", m["label_source"].value_counts().to_dict())
    print("notes:", m.loc[m.note != "", "note"].value_counts().to_dict())
    print("device: distinct =", m["device"].nunique(), "| NA =", int((m.device == "NA").sum()))
    print("device x source_category (top 8 devices):")
    top = m["device"].value_counts().head(8).index
    print(pd.crosstab(m.loc[m.device.isin(top), "device"], m.loc[m.device.isin(top), "source_category"]).to_string())
    print("capture_date: NA =", int((m.capture_date == "NA").sum()),
          "| year range:", m.loc[m.capture_date != "NA", "capture_date"].str[:4].agg(["min", "max"]).tolist())
    print("eligibility rules:" + ELIGIBILITY)


if __name__ == "__main__":
    main()
