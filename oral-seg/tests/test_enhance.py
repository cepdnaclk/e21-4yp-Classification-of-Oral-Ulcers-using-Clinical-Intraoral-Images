import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.enhance import METHODS, measure  # noqa: E402

rng = np.random.default_rng(0)
SMOOTH = cv2.GaussianBlur(rng.integers(0, 255, (128, 160, 3), dtype=np.uint8), (0, 0), 6)
IMG = np.clip(120 + 1.5 * (SMOOTH.astype(float) - 120) + [40, -10, -10] + rng.normal(0, 4, (128, 160, 1)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", METHODS)
def test_shape_type_and_input_untouched(name):
    before = IMG.copy()
    out = METHODS[name](IMG)
    assert out.shape == IMG.shape and out.dtype == np.uint8
    assert np.array_equal(IMG, before)


@pytest.mark.parametrize("name", [n for n in METHODS if n not in ("original", "high-pass ONLY")])
def test_colour_is_kept(name):
    assert measure(METHODS[name](IMG), IMG)["colour_change"] < 1.0


def test_directions():
    m = {n: measure(f(IMG), IMG) for n, f in METHODS.items()}
    o = m["original"]
    assert m["sharpen"]["sharpness"] > o["sharpness"] and m["sharpen"]["noise"] > o["noise"]
    for n in ("gaussian", "median", "bilateral"):
        assert m[n]["noise"] < o["noise"]
    assert m["high-pass ONLY"]["colour_change"] > 5
    dark = (IMG * 0.4).astype(np.uint8)
    assert measure(METHODS["gamma"](dark), dark)["lightness"] > measure(dark, dark)["lightness"]
