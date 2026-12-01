"""Shared image loading for the whole group (CLAUDE.md §5: one loading function).

Contract of load_image():
  * EXIF orientation is applied, so the array is upright as a viewer would show it.
  * Output is RGB uint8, shape (H, W, 3). Never BGR.
Use this everywhere instead of cv2.imread (which returns BGR) or bare PIL.Image.open
(which ignores EXIF rotation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXIF_ORIENTATION_TAG = 0x0112
# Orientations 5-8 swap width and height.
SWAPS_WH = {5, 6, 7, 8}


def exif_orientation(path: str | Path) -> int:
    """EXIF orientation tag (1-8); 1 if absent. Reads the header only."""
    with Image.open(path) as im:
        return int(im.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as upright RGB uint8 (H, W, 3)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
