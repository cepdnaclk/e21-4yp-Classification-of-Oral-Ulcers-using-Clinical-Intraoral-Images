import sys
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.postprocess import (clean, crop_box, crop_square, letterbox_image,  # noqa: E402
                                 min_area_from_training, pad_fraction, regions, resize_square,
                                 shift_box, square_box)


def test_clean_removes_specks_keeps_small_real_lesion_fills_holes():
    m = np.zeros((1000, 1000), bool)            # 1,000,000 px; min 0.03% = 300 px
    m[10:14, 10:14] = True                       # 16 px speck -> removed
    m[100:120, 100:120] = True                   # 400 px small lesion -> kept
    m[500:700, 500:700] = True                   # large lesion with a hole
    m[580:600, 580:600] = False                  # enclosed hole -> filled
    c = clean(m, 0.03)
    assert not c[10:14, 10:14].any()
    assert c[100:120, 100:120].all()
    assert c[580:600, 580:600].all()
    assert c.sum() == 400 + 200 * 200          # nothing grew outward


def test_clean_does_not_fill_open_notch():
    m = np.zeros((100, 100), bool)
    m[20:80, 20:80] = True
    m[40:60, 20:50] = False                      # notch open to the outside -> not a hole
    assert not clean(m, 0.0)[45, 25]


def test_regions_sorted_largest_first_with_prob():
    m = np.zeros((50, 50), bool)
    m[0:5, 0:5] = True
    m[20:40, 20:40] = True
    p = np.where(m, 0.9, 0.1)
    r = regions(m, p)
    assert [x["area_px"] for x in r] == [400, 25] and abs(r[0]["mean_prob"] - 0.9) < 1e-6
    assert (r[0]["x"], r[0]["y"], r[0]["w"], r[0]["h"]) == (20, 20, 20, 20)


def test_square_box_margin_and_centre():
    x0, y0, side = square_box(100, 200, 40, 20, margin=0.15)   # longer side 40 -> 52
    assert side == 52 and (x0 + side / 2, y0 + side / 2) == (120, 210)


def test_crop_square_pads_outside_photo_and_keeps_centre():
    img = np.full((100, 100, 3), 200, np.uint8)
    c = crop_square(img, -20, -20, 60)                          # sticks out top-left
    assert c.shape == (60, 60, 3)
    assert (c[:20] == 0).all() and (c[:, :20] == 0).all() and (c[20:, 20:] == 200).all()


def test_resize_and_letterbox_shapes():
    assert resize_square(np.zeros((900, 900, 3), np.uint8), 512).shape == (512, 512, 3)
    assert resize_square(np.zeros((60, 60, 3), np.uint8), 512).shape == (512, 512, 3)
    lb = letterbox_image(np.full((300, 400, 3), 255, np.uint8), 512)
    assert lb.shape == (512, 512, 3) and (lb[:64] == 0).all() and (lb[64:448] == 255).all()


def test_min_area_rule():
    assert abs(min_area_from_training(pd.Series(np.linspace(0, 1, 10001))) - 0.005) < 1e-9


def test_shift_box_slides_inside_photo_and_keeps_region():
    # region at the top-left edge of a 400x300 photo; pad mode would stick out
    x, y, w, h = 0, 10, 60, 40
    assert pad_fraction(*square_box(x, y, w, h, 0.15), 400, 300) > 0
    x0, y0, side = shift_box(x, y, w, h, 0.15, 400, 300)
    assert side == 78 and pad_fraction(x0, y0, side, 400, 300) == 0
    assert x0 <= x and y0 <= y and x + w <= x0 + side and y + h <= y0 + side


def test_shift_box_caps_at_short_side():
    # big region: square with margin = 240 x 1.3 = 312 > photo height 300 -> capped at 300
    x0, y0, side = shift_box(80, 30, 240, 200, 0.15, 400, 300)
    assert side == 300 and y0 == 0 and pad_fraction(x0, y0, side, 400, 300) == 0
    assert x0 <= 80 and 320 <= x0 + side


def test_shift_box_pads_only_if_region_longer_than_short_side():
    # region 350 wide in a 400x300 photo cannot fit any square inside the photo
    x0, y0, side = shift_box(20, 50, 350, 100, 0.15, 400, 300)
    assert side == 350 and 0 <= x0 <= 20 and pad_fraction(x0, y0, side, 400, 300) > 0


def test_crop_box_pad_mode_unchanged_and_bad_mode():
    assert crop_box(100, 200, 40, 20, 0.15, 1000, 1000, "pad") == square_box(100, 200, 40, 20, 0.15)
    with pytest.raises(ValueError):
        crop_box(0, 0, 1, 1, 0.15, 10, 10, "stretch")
