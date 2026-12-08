import math
import sys
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.data import letterbox  # noqa: E402
from oralseg.evaluate import (bootstrap_ci, content_box, hd95, largest_component,  # noqa: E402
                              score_image, size_bins, to_original)


def test_letterbox_roundtrip_restores_mask():
    """Mask -> cache size -> letterbox 512 -> back to original must land in the same place."""
    oh, ow = 3000, 4000
    m = np.zeros((oh, ow), np.uint8)
    m[600:1500, 2000:3200] = 1
    ch, cw = 768, 1024
    cache = A.Compose([A.Resize(ch, cw, interpolation=0)])(image=np.zeros((oh, ow, 3), np.uint8), mask=m)["mask"]
    lb = A.Compose(letterbox(512))(image=np.zeros((ch, cw, 3), np.uint8), mask=cache)["mask"]
    back = to_original(lb.astype(np.float32), content_box(ch, cw), oh, ow) > 0.5
    inter = (back & (m > 0)).sum()
    assert 2 * inter / (back.sum() + m.sum()) > 0.99


def test_content_box_portrait_and_landscape():
    assert content_box(768, 1024) == (64, 448, 0, 512)
    y0, y1, x0, x1 = content_box(1024, 461)
    assert (y0, y1) == (0, 512) and x1 - x0 in (230, 231)


def test_hd95_known_shift_and_empty():
    ref = np.zeros((100, 100), bool)
    ref[20:60, 20:60] = True
    pred = np.roll(ref, 5, axis=1)
    assert 4.5 <= hd95(pred, ref) <= 5.5
    assert hd95(ref, ref) == 0.0
    assert math.isnan(hd95(np.zeros_like(ref), ref))


def test_score_image_lesions_and_normal():
    inst = np.zeros((50, 50), np.uint8)
    inst[5:15, 5:15] = 1      # found
    inst[30:40, 30:40] = 2    # missed
    pred = np.zeros((50, 50), bool)
    pred[5:15, 5:15] = True
    row, les = score_image(pred, inst)
    assert row["has_lesion"] and math.isclose(row["dice"], 2 * 100 / (100 + 200))
    assert [l["detected"] for l in les] == [True, False]
    nrow, nles = score_image(pred, np.zeros_like(inst))
    assert not nrow["has_lesion"] and nrow["fp_any"] and nrow["fp_largest_px"] == 100 and nles == []


def test_largest_component():
    m = np.zeros((20, 20), bool)
    m[0:2, 0:2] = True
    m[10:15, 10:15] = True
    assert largest_component(m) == 25 and largest_component(np.zeros_like(m)) == 0


def test_bootstrap_groups_by_patient():
    # patient a: 9 images all 1.0; patient b: 1 image 0.0 -> mean over images 0.9
    df = pd.DataFrame({"patient_id": ["a"] * 9 + ["b"], "x": [1.0] * 9 + [0.0]})
    m, lo, hi = bootstrap_ci(df, "x", n=2000)
    assert math.isclose(m, 0.9) and lo == 0.0 and hi == 1.0  # resampling PATIENTS: can draw only b or only a


def test_size_bins_tertiles():
    b = size_bins(pd.Series(range(1, 10)))
    assert b[0] == -np.inf and b[-1] == np.inf and b[1] < b[2]
