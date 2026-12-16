"""Step 10: post-processing of predicted masks and lesion crops — dataset-independent.

Cleaning (rule-based, fixed before test):
  1. fill holes ENCLOSED by a predicted region (never grows a region outward)
  2. remove connected regions smaller than min_area_pct % of the image
     min_area_pct comes from TRAINING lesion sizes (min_area_from_training), never a guess
     and never tuned on test (CLAUDE.md §9: too high deletes real small lesions)

Crops: tight box around each cleaned region -> + margin on every side -> square (longer
side) -> cut from the ORIGINAL photo -> resize. No region left -> whole photo letterboxed,
fallback = 1. Two crop modes (both kept: their effect on the classifier is not known yet):
  pad   - square centred on the lesion, zero (black) where it leaves the photo
  shift - square capped at the photo's short side and slid inside the photo, so the space
          is filled with real tissue; black only if the region itself is longer than the
          photo's short side. Black padding is more common on large lesions (OCA), so with
          "pad" a classifier could learn "black border = cancer" (shortcut).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes

MIN_AREA_QUANTILE = 0.01  # 1st percentile of training lesion sizes ...
MIN_AREA_FACTOR = 0.5     # ... halved, as a safety margin for real small lesions


def min_area_from_training(lesion_pct: pd.Series, q: float = MIN_AREA_QUANTILE,
                           factor: float = MIN_AREA_FACTOR) -> float:
    """Minimum region size (% of image) = factor x q-quantile of TRAINING lesion sizes."""
    return float(factor * lesion_pct.quantile(q))


def clean(pred: np.ndarray, min_area_pct: float) -> np.ndarray:
    """bool HxW -> bool HxW: holes filled, regions < min_area_pct % of the image removed."""
    m = binary_fill_holes(pred)
    if not m.any():
        return m
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area_pct / 100 * m.size
    keep[0] = False
    return keep[lab]


def regions(mask: np.ndarray, prob: np.ndarray | None = None) -> list[dict]:
    """Connected regions, largest first: bbox (x, y, w, h), area, mean probability."""
    if not mask.any():
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[k])
        r = {"x": x, "y": y, "w": w, "h": h, "area_px": a, "area_pct": 100 * a / mask.size}
        if prob is not None:
            r["mean_prob"] = float(prob[lab == k].mean())
        out.append(r)
    return sorted(out, key=lambda r: -r["area_px"])


def square_box(x: int, y: int, w: int, h: int, margin: float) -> tuple[int, int, int]:
    """Square (x0, y0, side) centred on the box, side = longer side x (1 + 2 x margin).
    May extend beyond the photo; crop_square pads."""
    side = int(round(max(w, h) * (1 + 2 * margin)))
    side = max(side, 1)
    cx, cy = x + w / 2, y + h / 2
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


CROP_MODES = ("pad", "shift")


def shift_box(x: int, y: int, w: int, h: int, margin: float, W: int, H: int) -> tuple[int, int, int]:
    """Like square_box, but side capped at the photo's short side (never below the region's
    longer side) and the square slid inside the photo. The region always stays fully inside."""
    _, _, side = square_box(x, y, w, h, margin)
    side = max(min(side, W, H), w, h)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    if side <= W:
        x0 = min(max(x0, 0), W - side)
    if side <= H:
        y0 = min(max(y0, 0), H - side)
    return x0, y0, side


def crop_box(x: int, y: int, w: int, h: int, margin: float, W: int, H: int, mode: str) -> tuple[int, int, int]:
    if mode == "pad":
        return square_box(x, y, w, h, margin)
    if mode == "shift":
        return shift_box(x, y, w, h, margin, W, H)
    raise ValueError(f"unknown crop mode {mode!r}, expected one of {CROP_MODES}")


def pad_fraction(x0: int, y0: int, side: int, W: int, H: int) -> float:
    """Share of the square (0-1) that lies outside the photo = black in the crop."""
    ix = max(0, min(W, x0 + side) - max(0, x0))
    iy = max(0, min(H, y0 + side) - max(0, y0))
    return 1 - ix * iy / (side * side)


def crop_square(img: np.ndarray, x0: int, y0: int, side: int) -> np.ndarray:
    """Cut img[y0:y0+side, x0:x0+side], padding with 0 outside the photo."""
    H, W = img.shape[:2]
    out = np.zeros((side, side) + img.shape[2:], img.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + side), min(H, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def resize_square(img: np.ndarray, size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def letterbox_image(img: np.ndarray, size: int) -> np.ndarray:
    """Whole photo -> size x size, longest side fitted, padded with 0 (fallback crop)."""
    H, W = img.shape[:2]
    s = size / max(H, W)
    nw, nh = max(1, round(W * s)), max(1, round(H * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size) + img.shape[2:], img.dtype)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out
