"""PRE-01 + batch check for the REAL dataset (release v1.0). Counts and medians only.

Reads:  <derived_root>/manifest/manifest_v0.csv and the release images.csv (no image files)
Writes: <derived_root>/reports/explore_v1.0.txt
Descriptive only: nothing here selects or excludes images.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.paths import load_paths  # noqa: E402

MEASURES = ["sharpness", "brightness_mean", "dark_frac", "clipped_frac", "saturation_mean"]
INPUT = 512


def main() -> None:
    P = load_paths()
    P.check(need_annotations=False)
    man = pd.read_csv(P.derived_root / "manifest" / "manifest_v0.csv", dtype={"image_id": str}, keep_default_na=False)
    rel = pd.read_csv(P.imagewise_csv, dtype={"image_id": str}, encoding="utf-8-sig")
    df = man.merge(rel[["image_id", *MEASURES]], on="image_id", validate="one_to_one")
    assert len(df) == len(man) == len(rel) and df[MEASURES].notna().all().all()

    out: list[str] = []

    def show(title: str, x) -> None:
        out.append(f"\n## {title}\n{x.to_string() if hasattr(x, 'to_string') else x}")

    df["long"], df["short"] = df[["width", "height"]].max(axis=1), df[["width", "height"]].min(axis=1)
    df["aspect"] = (df["long"] / df["short"]).round(2)
    show("Image size in pixels (upright)", df[["width", "height", "long", "short"]].describe(
        percentiles=[.05, .25, .5, .75, .95]).round(0).astype(int))
    show("Most common sizes", df.groupby(["width", "height"]).size().sort_values(ascending=False).head(8))
    show("Aspect ratio long/short (share %)", (100 * df["aspect"].value_counts(normalize=True)).round(1).head(6))
    show("Shape", {"landscape": int((df.width > df.height).sum()), "portrait": int((df.width < df.height).sum()),
                   "square": int((df.width == df.height).sum())})
    for s in (INPUT, 1024):
        show(f"Images with longest side below {s} (would be enlarged)", int((df["long"] < s).sum()))
    pad = 1 - df["short"] / df["long"]
    show(f"Black padding after {INPUT} letterbox, share of the square", pad.describe(percentiles=[.5, .95]).round(2))

    n = df.groupby("patient_id").size()
    show("Images per patient", n.describe(percentiles=[.5, .9, .99]).round(1))
    show("Patients with one image / with 10 or more", f"{(n == 1).sum()} / {(n >= 10).sum()}")

    cat = df["source_category"].str.strip().str.upper().replace("", "(blank)")
    g = df.groupby("batch")
    t = pd.DataFrame({"images": g.size(), "patients": g["patient_id"].nunique(),
                      "long_med": g["long"].median().astype(int), "low_res%": (100 * g["quality_flag"].apply(lambda q: (q == "low_res").mean())).round(1),
                      "blur%": (100 * g["quality_flag"].apply(lambda q: (q == "blur").mean())).round(1),
                      "sharp_med": g["sharpness"].median().round(0), "bright_med": g["brightness_mean"].median().round(0),
                      "satur_med": g["saturation_mean"].median().round(2)})
    show("Per batch", t)
    show("Recorded category (raw text, NOT our labels) by batch", pd.crosstab(df["batch"], cat))
    show("Images with a histopathology entry, by batch", df[df["source_histopath_diagnosis"].str.strip() != ""].groupby("batch").size())

    between = {}
    for m in MEASURES:
        gm = df[m].mean()
        between[m] = round(float((g.size() * (g[m].mean() - gm) ** 2).sum() / ((df[m] - gm) ** 2).sum()), 2)
    show("Share of variation explained by batch (0 = none, 1 = all)", pd.Series(between))
    pc = pd.crosstab(cat, df["quality_flag"])
    show("Quality flag by recorded category", pc)

    fp = P.derived_root / "reports" / "explore_v1.0.txt"
    fp.parent.mkdir(parents=True, exist_ok=True)
    text = f"Release exploration: {len(df)} images, {df.patient_id.nunique()} patients" + "\n".join(out) + "\n"
    fp.write_text(text)
    print(text + f"\nwrote {fp}")


if __name__ == "__main__":
    main()
