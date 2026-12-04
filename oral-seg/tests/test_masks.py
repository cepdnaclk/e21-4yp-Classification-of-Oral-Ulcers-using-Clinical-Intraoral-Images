import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.masks import (  # noqa: E402
    load_mask, polygon_area, polygons, rasterize_instances, rasterize_union, save_mask, self_crossings,
)

SQUARE = [10, 10, 30, 10, 30, 30, 10, 30]  # flat form, exact area 400


def test_flat_and_nested_forms_equal():
    a = rasterize_union([SQUARE], 50, 50)
    b = rasterize_union([[SQUARE]], 50, 50)
    assert np.array_equal(a, b)


def test_square_location_and_area():
    m = rasterize_union([SQUARE], 50, 50)
    ys, xs = np.nonzero(m)
    assert set(np.unique(m)) == {0, 1}
    assert 10 <= xs.min() <= 11 and 29 <= xs.max() <= 30  # in the right place
    assert 400 <= m.sum() <= 441  # exact 400; OpenCV includes the boundary
    assert polygon_area(polygons(SQUARE)[0]) == 400


def test_xy_not_swapped():
    # wide, short rectangle: x 0..40, y 0..10
    m = rasterize_union([[0, 0, 40, 0, 40, 10, 0, 10]], 50, 50)
    ys, xs = np.nonzero(m)
    assert xs.max() - xs.min() > ys.max() - ys.min()


def test_polygon_outside_image_is_clipped():
    m = rasterize_union([[-20, -20, 70, -20, 70, 70, -20, 70]], 50, 50)
    assert m.shape == (50, 50) and m.all()


def test_small_lesion_on_large_stays_visible():
    big = [0, 0, 40, 0, 40, 40, 0, 40]
    small = [15, 15, 20, 15, 20, 20, 15, 20]
    inst, info, _ = rasterize_instances([small, big], 50, 50)  # small given first on purpose
    assert set(np.unique(inst)) == {0, 1, 2}
    assert all(d["visible_px"] > 0 for d in info)
    assert info[0]["poly_area"] > info[1]["poly_area"]  # largest drawn first


def test_empty_mask_for_no_polygons():
    inst, info, dropped = rasterize_instances([], 20, 30)
    assert inst.shape == (20, 30) and inst.sum() == 0 and info == [] and dropped == 0


def test_degenerate_polygons_dropped():
    click = [5, 5, 5, 5, 5, 5]          # 1 distinct point
    line = [5, 5, 10, 10, 5, 5]         # 2 distinct points, zero area
    inst, info, dropped = rasterize_instances([SQUARE, click, line], 50, 50)
    assert dropped == 2 and len(info) == 1 and set(np.unique(inst)) == {0, 1}


def test_self_intersecting_fills_whole_enclosed_region():
    # A square whose last two vertices are swapped: a "bow-tie" (figure-eight).
    bowtie = np.array([[10, 10], [30, 10], [10, 30], [30, 30]], float)
    assert self_crossings(bowtie) == 1
    assert self_crossings(polygons(SQUARE)[0]) == 0
    m = rasterize_union([bowtie.ravel().tolist()], 50, 50)
    # both triangular lobes filled: ~ 2 x 100 px (+ boundary), not 0 and not one lobe
    assert 180 <= m.sum() <= 280
    assert m[12, 20] == 1 and m[28, 20] == 1   # top and bottom lobes
    assert m[20, 12] == 0 and m[20, 28] == 0   # left/right notches are outside


def test_png_roundtrip(tmp_path):
    inst, _, _ = rasterize_instances([SQUARE, [35, 35, 45, 35, 45, 45, 35, 45]], 50, 50)
    p = tmp_path / "m.png"
    save_mask(p, inst)
    assert np.array_equal(load_mask(p), inst)
