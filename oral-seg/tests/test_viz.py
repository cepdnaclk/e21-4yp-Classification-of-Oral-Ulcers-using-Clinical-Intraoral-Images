import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.viz import RED, overlay, panel  # noqa: E402


def make(h=400, w=600):
    img = np.full((h, w, 3), 128, np.uint8)
    les = np.zeros((h, w), np.uint8)
    les[100:200, 300:400] = 1          # lesion in the upper-right area
    cav = np.zeros((h, w), np.uint8)
    cav[50:350, 50:550] = 1
    return img, les, cav


def test_red_lands_where_the_lesion_is():
    img, les, cav = make()
    orig, ov = overlay(img, les, cav, max_side=600)  # no scaling
    diff = np.abs(ov.astype(int) - orig.astype(int)).sum(2) > 0
    # lesion interior tinted towards red, background away from all edges untouched
    assert ov[150, 350, 0] > orig[150, 350, 0] and ov[150, 350, 1] < orig[150, 350, 1]
    assert not diff[300, 150]
    assert RED[0] == 255


def test_downscale_keeps_alignment():
    img, les, cav = make(2000, 3000)
    les[:] = 0
    les[500:1000, 1500:2000] = 1
    _, ov = overlay(img, les, cav, max_side=600)  # scale 0.2
    assert ov.shape[:2] == (400, 600)
    assert ov[150, 350, 0] > 128 and ov[150, 350, 1] < 128   # (750,1750)*0.2 -> inside lesion


def test_size_mismatch_is_an_error():
    img, les, cav = make()
    with pytest.raises(AssertionError, match="size mismatch"):
        overlay(img[:, :-1], les, cav)


def test_panel_shape():
    img, les, cav = make()
    p = panel(img, les, cav, "t", max_side=600)
    assert p.shape == (400 + 40, 600 * 2 + 8, 3) and p.dtype == np.uint8
